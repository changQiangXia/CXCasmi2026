先说结论：**当前最大风险不是模型不够大，而是把 `0.903` 的“候选内条件 MRR”误当成端到端能力。** `0.526` 是 `S12b` 的 LB，`S19-v4` 尚未上分，因此现在还不能把 `0.474` 直接解释成 `S19` 的误差。若把端到端近似写成：

```text
MRR_end2end ≈ P(真结构进入最终候选集) × MRR_conditional
```

当 `MRR_conditional ≈ 0.90` 时，`0.526` 反推出的有效候选命中率只有约 `0.58`；即使 LB 人群漂移使条件 MRR 只有 `0.82`，候选命中率也只有约 `0.64`。这不是普通“再调一点模型”的缺口，而是**候选宇宙和合议门已经消耗了大部分上限**。

但我不完全同意 Claude 的第 1 条：不能直接拿 `S19` 去对 1.5M pool 暴力全打分。这样会受到先验漂移、公式错误、候选集尺寸变化和旧 source prior 的共同污染。正确方向是建立**可审计的候选级联**，而不是换一个更大的“花园水管”。

## 1. 六个假设的裁决

| 方向 | 裁决 | 关键理由 |
|---|---|---|
| H1-A Full-Pool Retriever | **最高优先级，但必须级联化** | 真结构不在候选集时，任何 reranker 贡献都是 0。当前 `result[-1]` 只给 outsider 一个 Rank-25 席位，属于结构性上限错误。 |
| H1-B V66AG Replay | **前置基础设施，不是独立增益** | 没有逐 query 的候选和排序 trace，所有 `rrf_order(weight=0.15)` 重调都是盲调。要求 replay 后 rank 与 S12b/S18a/S19 完全一致。 |
| H2 CrossMAGMa Graph | **强，但只能在候选召回修好后执行** | 它能把 H1P 的条件残差从 0.097 往下压，但无法解决 Top-35 之外 15%–30% 的真结构缺失。 |
| H4a Cross-Spectrum Transformer | **强且低风险，应排在 CrossMAGMa 前** | 多极性、多 CE 是真信号。但必须在 adduct-normalized neutral fragment 坐标上做 attention，不能直接对原始 m/z 做跨谱 attention。 |
| H4b Graph + Multi-FP tower | **中优先级** | 对 Top-35 有用；对 1.5M pool 做 GNN 预计算是 T4 部署负担。图塔应该只进入 cross-ranker，不进入全池召回。 |
| H4c 25M + MassBank + 160k steps | **当前不是 Top 3，暂缓** | 8.5M→25M 是约 3 倍参数、1.5–2 倍步数，可能消耗 3–5 天，却没有先证明瓶颈在模型容量。 |
| H3 Full Forward Simulator | **7 天内 Kill** | “物理上正确”不等于“7 天内能从候选宇宙中救回人”。完整 29-adduct 强度生成器的组合空间、长尾和推理成本都过高，只能降级成便宜的特征。 |
| H5 Transductive / TTA | **Kill 主排序用途** | 400 个无标签 test 节点不足以可靠传播标签。最多允许做候选并集 shadow experiment，不允许改变最终排序。 |

Claude 没明确拆开的一个关键点是：**H1-A 和 H1-B 的 ROI 完全不同。A 可能带来真正的新候选，B 只是防止现有候选被旧融合器浪费。** 必须分别测量。

## 2. 真正缺的四个数学部件

### 2.1 Formula–Adduct Mass-Lattice Retrieval

不要用类似 `v1 rank < 25` 作为真结构进入神经 reranker 的门。改为从 pool 反向生成候选：

对于候选结构 `c`、公式 `F(c)`、adduct `a`、电荷 `z_a`，理论 precursor 为：

```text
μ(c,a) = (M(F(c)) + m_a) / |z_a|
ρ(q,c,a) = (precursor_mz_q - μ(c,a)) / μ(c,a) × 1e6
```

只保留：

```text
|ρ| <= τ_instrument
```

然后取公式头 Top-K（建议同时测 `K=1/5/11`），对 pool 做：

```text
U_q = {c | formula(c) ∈ TopK_formula(q),
          min_a |ρ(q,c,a)| <= τ}
```

这个集合再经过 H1P dense score → Top-512 → CrossMAGMa Top-35 → 输出 25。

它能严格回答四个不同损失：公式头错、adduct/质量门错、结构检索错、合议门错。当前系统把这些都混成一个“没进 Top-25”。

### 2.2 用 calibrated listwise posterior 取代固定 RRF

`rrf_order(0.15)` 的根本问题不是 0.15 这个数，而是它把不同候选源的 rank 当成可直接线性融合的量。应改为：

```text
p(c | q, C_q) = softmax_c[
    s_H1P(q,c)
  + β_formula · formula_rank_feature
  + β_mass · mass_residual_feature
  + Σ_s β_s · isotonic_hit_prob(source_rank_s(q,c))
]
```

其中每个 `β_s` 在 CV-v4 的 OOF 数据上学习。普通 RRF 假设：

```text
score_s(c) ≈ -log(1 + rank_s(c))
```

但旧 `v1=0.663` 时学到的斜率，在 `H1P=0.90` 时已经不应保持不变。需要学习的是候选源的**命中概率映射**，不是继续调一个全局权重。

H1P 分数也必须做候选集内 log-sum-exp 归一化。候选集从 45 扩到 512 后，原始 cosine 或 logit 的尺度会发生系统漂移。

### 2.3 Multi-Spectrum Bayesian score aggregation

现在的 bag/K=2 方法、embedding 平均或固定质量权重，会丢掉不同极性提供的“否定证据”。更合理的第一版不是立即上 Set Transformer，而是：

```text
log P(c | S_1...S_n) =
    log prior(c)
  + Σ_i w_i · [log p_i(c) - logsumexp_{c'∈C_q} log p_i(c')]
```

其中 `w_i` 是 spectrum-quality head 的函数，按 polarity、CE、peak count、precursor confidence 变化。

这比直接平均谱 embedding 更强，因为它保留了“某候选与负离子谱不兼容”这一事实。先做这个低成本 A/B；只有它证明跨谱交互仍有残差，再上 joint set transformer。

如果做 set transformer，每个谱的峰在进入跨谱 attention 前必须先做 adduct-normalized neutral-mass 变换：

```text
neutral_fragment_mass ≈ |z| × peak_mz - ion_adduct_shift
```

否则 `[M+H]+`、`[M-H]-` 的同一 fragment 落在不同 m/z，attention 学到的会主要是坐标错位。

### 2.4 MRR 是排序指标，不是候选独立分类指标

每个候选应输出一个校准后的“它是真结构”的后验，并按后验降序。固定 `35/50/15` blend 只是当前几个点的插值，没有处理“不同 query 的模型置信度不同”。

建议的 Top-35 小 meta-ranker 不一定是大模型，LightGBM LambdaRank 都可能足够。特征必须包含：

- H1P/H2P score、候选集内 softmax、与第一名的 margin；
- formula rank、质量残差、adduct compatibility；
- `v1`/FPNet/outsider source rank 的 isotonic 命中概率；
- spectrum 数量、极性组合、CE、quality gate；
- exact-mass MAGMa fragment match count；
- candidate source one-hot、是否 outsider、incumbent rank；
- 候选与 H1P Top-1 的 Tanimoto，防止同族候选被机械一起抬高。

这会比继续调固定标量更直接地利用 4,120 个 CV 分子。

## 3. 先做真正的误差分解

定义每个 query 的最终真结构排名 `r_q`，缺席记 `r_q=∞`：

```text
MRR = (1/Q) Σ 1/r_q
CR@K = (1/Q) Σ 1[r_q <= K]
ranking_loss@K = CR@K - MRR
```

`CR@25` 是“候选召回 + 合议门”的天花板；`CR@25 - MRR` 才是真正的 Top-25 内排序损失。

按流水线把失败拆成互斥阶段：

1. `E_formula`：真 formula 不在预测 formula Top-K；
2. `E_adduct`：没有 adduct 在 tolerance 内；
3. `E_retrieval`：真结构在 `U_q`，但没进 dense Top-K；
4. `E_consensus`：真结构进入 union，但被当前 finalization 丢掉；
5. `E_rank`：进入最终 25，但排在第 2–25。

同时做五个 counterfactual：

- `A0`：实际 `S19-v4`；
- `A1`：给真实 formula，其他不变；
- `A2`：给真实 formula，并把真结构注入 pre-consensus union；
- `A3`：真实结构注入后，绕过 Rank-25 outsider 限制，直接统一重排；
- `A4`：使用预测 Top-5 formula 的可部署 retrieval；
- `A5`：完美候选召回且真结构排第一，得到候选天花板。

`A3-A2` 是 V66AG throttle，`A2-A1` 是 recall，`A1-A0` 是 formula，`A5-A1` 是候选上限。由于 oracle 可能重叠，如果要做更严格的贡献归因，再对 formula/retrieval/consensus/ranker 四个模块做 Shapley decomposition。

若按 400 个 test molecule 等权，MRR 的颗粒度为：

- 一个 query 从完全缺失救到 Rank-1：`+1/400 = +0.0025`；
- 从 Rank-2 救到 Rank-1：`+0.00125`；
- 从 Rank-25 救到 Rank-1：`+0.0024`。

所以 LB `+0.01` 已经需要约 4 个完整 Rank-1 rescue。CrossMAGMa 在若干难异构体上的局部提升，很容易被稀疏候选缺失和 LB 粒度淹没。

## 4. ROI 最高的四个方向

### Top 1：Formula–adduct 全池级联召回 + 去掉 Rank-25 限制

**预期**：通过 recall audit 后，相对 `S19-v4` 约 `+0.008–0.035 LB`，中位预期 `+0.015` 左右。若当前候选命中率低于 0.75，可能更高；若已经高于 0.90，则迅速降级。

**成本**：本地 16–30 小时；T4 预计算 embedding 约 20–90 分钟，retrieval 5–20 分钟。

**实现**：公式索引、29-adduct mass lattice、H1P embedding Top-512、统一候选 union、无 Rank-25 特殊插入。1.5M × 384 FP16 仅有约 1.15 GB，可离线预计算并分块保存；候选塔应先对 sparse Multi-FP 做 sparse matmul，避免 T4 上重复计算 1.5M 次 dense MLP。

**主要失败模式**：formula Top-5 覆盖不足；旧 source prior 把大量 outsider 压在底部；新增候选改变 softmax 分布后 top-1 指标下降。

### Top 2：End-to-end calibrated listwise meta-ranker

**预期**：在统一候选集上约 `+0.002–0.012 LB`。它通常不是最大突破，但成功率高、T4 代价极低。

**成本**：8–16 小时工程和 CPU 训练；T4 基本可忽略。

**关键点**：使用完整 end-to-end candidate trace 训练，而不是“人工构造近金候选集”训练。候选集必须来自与推理完全相同的阶段。否则 meta-ranker 学到的是验证集生成本身不存在的分布。

### Top 3：S20-H1P-X，多谱后验聚合 + 小规模 listwise fine-tune

**预期**：本地条件 MRR 约 `+0.005–0.015`，反映到 LB 约 `+0.002–0.010`。

**成本**：4080 上 16–24 小时；T4 额外推理 1–3 分钟。

**先做版本**：score-level reliability-weighted log-odds aggregation，不立即换整个架构。

**再做版本**：adduct-normalized cross-spectrum Set Transformer，配合 EMA。

**损失函数**：对每个 query 构造 candidate list，使用 candidate-list softmax/Plackett-Luce。硬负样本从当前模型 Top-K、同 formula、Tanimoto >0.5 的非真结构采样。不要用任意高 Tanimoto 结构作为负样本，需先 canonicalize，避免立体异构体、盐型、同结构重复被当成 false negative。

### Top 4：S21 CrossMAGMa，Peak × Cleavage cross-attention

**预期**：在真结构已进入 Top-35 的条件下，增量约 `+0.002–0.012 LB`；本地条件 MRR 约 `+0.008–0.025`。

**成本**：24–40 小时本地训练；T4 约 30 秒–3 分钟，取决于实现，不要相信未 profile 的 30 秒估计。

**数学形式**：

```text
B_{i,k} = max_r exp(-(m_i - μ_{k,r})² / 2σ_r²)

attention_logit(i,k) =
    <Wq h_i, Wk g_k> / sqrt(d)
  + λ_mass · B_{i,k}
  + λ_shift · shift_prior
  + λ_loss · neutral_loss_prior
```

其中 `k` 是 candidate 的 bond-cleavage/substructure token，`r` 包括 H-shift 和共同 neutral loss。Evoformer 的 P×P mass-diff bias 是 generic peak interaction；CrossMAGMa 的关键新增量是 candidate-conditioned cleavage token，因此理论上确实能解决同 formula/高 Tanimoto 异构体。

但这只能在 `P(target ∈ Top35)` 足够高时执行。若该概率只有 0.75，CrossMAGMa 的 30% 局部提升会被乘法稀释。

## 5. CV-v4 必须在修改 retrieval 前锁定

建议把现有 4,120 CV-v3 固定拆成：

- `D_dev=2,920`：允许调 retrieval、meta-ranker；
- `D_lock=1,200`：一旦开始改候选合并逻辑就冻结，只看最终 gate；
- 646 timsTOF stress 继续作为回归集，不算独立 lock。

Val1000 已经被多次使用，不能再当最终证据。

CV 构造要求：

1. 所有 split 以 molecule 为单位，同一分子的所有 spectra/polarity/CE 必须同 fold。
2. 主 split 用 Bemis-Murcko scaffold cluster，副 split 用随机结构和 instrument/polarity 分层。
3. 每次候选生成从 raw spectra 开始，禁止使用 truth formula、truth candidate 或 truth rank。
4. 训练 listwise/meta-ranker 必须使用 OOF 候选 trace，不能在 lock 上拟合任何 isotonic/温度参数。
5. 同时报告 test-like propensity-weighted MRR 和未加权 MRR。LB 是 400 个 test 分子的另一分布，不能直接拿 Val1000 的 `0.9` 外推。
6. 至少报告 `MRR`、`CR@25/50/128/512`、`MRR|in@25`、`Formula@1/5/11`、top1 accuracy、single-spec、low-spec、novel-scaffold、dual-polarity、peak-count 分层。
7. 做 scaffold-cluster paired bootstrap。候选修改必须比较同一 query 的配对差值，而不是两个独立均值。
8. T4 full pipeline 目标小于 6 小时，8.5 小时只是硬上限，不是设计目标。
9. 加一项形如 `assert replay_rank == known_S12b_rank` 的逐 query 回归测试。仅 smoke GREEN 不够；`neural_fp` 9× scale mismatch 正是这种测试应该提前抓到的。

建议 Gate：

- `ΔMRR_lock >= +0.003`，且 paired bootstrap 95% CI 下界大于 0；
- `CR@25` 或新的主候选容量下 `CR` 不得下降；
- hard、hard_highpeak、tof2k、np1500、single-spec 中，任何 panel 的退化不超过 `-0.001`；
- 至少 4/5 panel 有正向点估计；
- top1 不出现超过 `-0.002` 的显著退化；
- 若候选扩展导致条件 MRR 下降，不能只用 `CR@512` 上升掩盖；
- 任何 D_lock 失败直接回滚，不允许继续在同一 lock 上改参数。

## 6. Kill / Trap List

- **完整 forward simulator 现在 Kill。** 把物理信息降级为 CrossMAGMa 或 meta-ranker 的 `MAGMa exact-fragment match` 特征；不要生成完整 intensity distribution。
- **Transductive test graph 只允许 shadow candidate union。** 不允许改最终排序。若 OOF 上候选 recall 增益低于 1%，彻底删除。
- **不要在召回问题未解决时启动 25M/160k step。** 8.5M 先做 EMA、listwise hard negatives 和更长 fine-tune，ROI 更高。
- **不要给 1.5M pool 做 GNN。** 图模型只对 Top-512/Top-35 candidate 运行。
- **不要继续盲扫固定 RRF 权重。** 先 replay，再学 source calibration。
- **不要把 outsider 固定在 `result[-1]`。** 它直接把一个可能正确的候选限制在最大 `1/25` 的贡献。
- **不要用 Public LB 做细粒度早停。** 400 分子上单个 Rank-1 事件约 0.0025，很多“提升”可能只是几个 query 的波动。
- **不要先追求“物理完整”，再追求终点指标。** 这个竞赛的终点是候选命中后 Rank-1；错误链路越早出现，后面物理模型越精妙也只是零。
- **MassBank/wave6 先做许可和来源 allowlist。** 105k 对 2.42M 只有 4.4% 增量，不应在未确认零 NIST 合规前进入关键路径。

## 7. `S20 -> S22` 七日战斗计划

### S20：Recall-Fusion，Dec 7–9

目标：把候选宇宙和旧合议门的浪费消灭掉。

交付：

- 精确 V66AG replay；
- `formula + 29-adduct + mass` full-pool 索引；
- H1P dense retrieval Top-512；
- 删除 Rank-25 特殊插入；
- source-calibrated listwise meta-ranker；
- CV-v4 recall audit、shapley/顺序反事实分解。

现实目标：相对当前 anchor 提升 `+0.008–0.035 LB`。不要在此期间同时启动 CrossMAGMa 大训练。

### S21：条件排序器，Dec 10–12

只允许在 S20 通过候选 gate 后执行。

两条并行可选项，但最终只留一条：

- `H1P-X`：多谱 reliability-weighted log-odds + listwise hard negative fine-tune；
- `CrossMAGMa`：Top-35 peak/cleavage cross-attention。

若 CrossMAGMa 在 Dec 12 12:00 UTC 前没有取得一个可部署 prototype 和本地显著增益，立即 Kill。不要把“明天可能收敛”带入最后两天。

现实增量：相对 S20 约 `+0.003–0.015 LB`。

### S22：锁定与蒸馏，Dec 13–14

- 用 OOF 后验做 S20 与 S21 的 trust-region 融合；
- 只在有独立验证优势时做 EMA/model soup；
- 最终全部模型蒸馏/固化到 T4 可执行路径；
- 两次完整 Kaggle offline dry run，核对候选数、输入尺度、float64 mass transform 和输出 rank；
- 保留 S20 作为 fallback submission；
- 最终 refit 只改权重，不改数据清洗、候选规则和超参数。

现实增量：`+0.001–0.005 LB`。

综合现实目标应是 `0.55–0.59`，如果候选 recall audit 显示当前 `CR@25 < 0.75` 且新 retrievr 能把它推到 `>0.90`，才有可能摸到 `0.60+`。不要在 audit 前承诺更高。

## 8. 立即开始的 #1 实验

启动 `S20-RecallCounterfactualAudit`，不要先训练新模型。

具体步骤：

1. 冻结 `S19-v4` commit、seed、候选 trace 和当前 submission。
2. 在 4,120 CV-v3 上从 raw spectra 重放到 `build_consensus + parallax_physical + Wave-7`，逐 query 保存 `v1/FPNet/primary/outsider/pre-consensus/final-rank25`。
3. 断言 S12b replay 的每个 rank 完全一致；再分别 replay S18a、S19。做不到就不要改 consensus。
4. 建 pool formula index 和 29-adduct mass index，先用真实 formula 做诊断臂，再用 Formula Top-1/5/11 做可部署臂。
5. 对每个 query 计算真结构在公式/adduct 过滤后的全候选中的 H1P rank，扫 `K=25/50/128/256/512`。
6. 输出 `CR@K`、`MRR|in@K`、formula recall、adduct-pass、pool coverage，以及 `CR@25-MRR` 排序损失。
7. 运行 `A3` 去掉 Rank-25 outsider 限制，但保留当前 scorer，先测纯 V66AG throttle。
8. 只在真实评估阶段使用 label，生产 candidate generator 里绝对不能看到 truth formula 或 true candidate。
9. 按 `n_spec`、单谱/低谱、极性、CE、instrument、novel scaffold、hard/highpeak/tof2k/np1500 全部分层。
10. 若 `CR@25 < 0.80` 而 Top-512 recall 明显上升，下一步立即实现公式–adduct retention；若 `CR@25 > 0.90` 但 `MRR|in@25 < 0.78`，下一步才切到 H1P-X/CrossMAGMa。

这个实验不需要新训练，能在约半天内把“我们到底离极限有多远”从口号变成可证伪的数字。现在最重要的不是把 8.5M 变成 25M，而是先确认：**H1P 到底有没有机会看到正确答案。** 如果没有，后面的 cross-attention 和 forward simulator 都只是给 Rank-25 的候选做更精致的排序。

说明：本机 `exec` 被 `bwrap` namespace 权限错误阻断，我未能实际打开源码；以上把用户明确给出的 `parallax_physical.py:152 -> result[-1]`、`rrf_order(weight=0.15)` 和已验证实验数字作为事实，不臆造未读代码内容。