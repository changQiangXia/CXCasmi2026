先给结论：公开区 `0.526` 强，不是“四个网络比一个网络强”，而是它把分子结构解析拆成了一条**证据防火墙式的决策链**：

> 扩大候选 → 校准公式/adduct → 用物理生成与真实异构体验证拆同分异构 → 只在可信子空间内局部融合 → 对不确定人群主动弃权。

它不是追求“全局大模型一次排对所有”，而是在不同失败轴上各放一个专家，并严格限制每个专家能改哪几个位置。`0.526` 的真正价值，是这套**条件化、可弃权、不互相覆盖的决策结构**；单纯复刻四个 checkpoint 并没有意义。

---

## 一、`0.526` 到底强在哪里

### 1. 它修的是四个不同信息轴

| 决策轴 | jnliang 的机制 | 根本作用 | 性质 |
|---|---|---|---|
| 候选是否存在 | `TOP_NEIGHBOURS 8→12`、V66 analog、AN2、VT 列表 | 强模型不可能排序一个根本没进候选池的结构 | 零风险工程杠杆，但 `12` 附近可能过拟合公榜 |
| 分子式是否可信 | 5 ppm 质量、`formula_consensus`、PubChemLite docs | 防止谱图相似但公式不通的候选冒头 | 有效，但会偏向化合物库中常见分子 |
| Ion/adduct 身份是否正确 | `GLACIER H1N1`：有 `[M+H]+` 时删 Na；没有时从 `[M+NH4]+` 或 `[M-H2O+H]+` 做前体重标定和峰截断 | 查询谱的“前体身份”错了，后续再强的模型也是在看错题 | 真结构护城河之一 |
| 同式异构体能否区分 | V10 前向碎片生成、V11 真实同式异构体双向 Peak↔Atom、丢失取代基定位、missing-peak 负证据 | 这是候选排序里最难、最贴近化学本质的一段 | 真结构护城河 |
| 证据是否新鲜 | Formula Consensus/AN2 改变候选和顺序后，再重算 ICE/GL、V10/V9/CP/V11 | 防止旧排序上的证据被错误嫁接到新候选 | 纯工程，但常常直接决定成败 |
| 排序修改是否有界 | `FUSE_KEEP1=True`、只融合 R2–25、exact formula group、missing→z=0、相同 slot 放回 | 防止全局归一化把不同公式的候选互相污染 | 高价值工程 |
| 哪些分子不该动 | STRAT 把 weak 全部回滚；SP524 只在 weak 上做极高门槛的双验证 | 对不确定人群主动弃权，而不是强行“帮忙” | 强鲁棒性，阈值有公榜拟合风险 |
| 多模态专家如何投票 | 正离子 `[0.25 ICE, 0.25 GL, 0.22 V10, 0.10 V9, 0.10 CP, 0.08 V11]`；负离子/ICE-blind 走 forward-only 权重 | 不同证据在该模式下是否可信，分别处理 | 方向正确，具体权重不是护城河 |

### 2. 真正的不可替代机制只有三层

第一层是**物理约束下的生成式碎片模拟**。V9/V10 不是再学一个“候选是否像谱图”的黑盒，而是从结构生成 direct cleavage、H 迁移、Na/K、H2O/CO2/NH3 等带原子组成门的离子空间，再用 `3 mDa` 单链接聚合、`mz^0.75` Stein-Scott 和 Entropy JS 去比对。它的价值在于没有候选池负样本也能评分，而且物理通道与普通光谱嵌入天然正交。

第二层是**真实同式异构体的双向验证**。V11 最硬的不是“12.3M 参数”，而是：

- 负样本来自 242,829 个真实测量同式结构，不是候选池随机 decoy；
- 多条 CE/极性谱同时编码；
- exact-mass neutral-loss map 能把 `prec_mz - peak_mz == m_lost` 对应到具体原子；
- Peak→Atom 找正向碎片支持，Atom→Peak 找“这个原子环境应该出现却没有出现”的负证据；
- 不做 candidate-to-candidate set attention，降低集合构成 shortcut。

这解决的是同一个公式内“哪个异构体更像真实测量谱”的问题，和 S19-H1P 那类广谱候选打分不是一回事。

第三层是**adduct 规范化加新鲜 ICE/GL**。H1N1 在 `MW>=450` 的 held-out Enveda timsTOF 数据上有 `+0.094 MRR` 的报告，说明它不是小修小补，而是直接修复查询谱的前体表示。它必须在 Formula Consensus/AN2 后重算，否则就是拿旧题面做新题。

### 3. 哪些是可复用工程杠杆

这些不需要相信四个神经网络，也不需要私有训练数据：

- `TOP_NEIGHBOURS=12`，但保持 `MIN_SCORE=0.5` 严格门槛；
- weak/nonweak 路由；
- `FEUS_KEEP1`、R1 后置冻结；
- 同公式组内 z-score、missing→0、slot-preserving；
- AN2 高置信 analog 插 Rank 2；
- SP524 在 weak 上只动 R2/3/5；
- FC 阶段允许 R2–4 超过 R1，之后才锁定；
- 正离子、负离子、ICE/GL-blind 分开权重；
- 候选集合改变后全量重算证据。

这些是 `0.526` 真正能被安全搬运的部分。

### 4. 哪些只是 124 分子上的噪音风险

- `+0.001` 级别的 TOP12、GL policy、FUSE 单因子结果，不能脱离“多次实验和 79-arm 搜索”看；
- `.825`、`.80`、`-.5`、top 50%、`.045/.085/.10`、六位专家权重都可能是公榜局部最优；
- V9 与 V10 属于同一前向生成家族，V7 与 V11 也有显著原子物理重叠。四个 checkpoint 并不等于四个独立证据；
- 2-seed `0.60*CV + 0.40*FINAL` 是稳定性设计，不是新的化学信息；
- V10/V9/V7/V11 checkpoint 没有训练器/数据 manifest，**公榜结果无法作为 prize-eligible 终稿的证据**。

所以准确的定性是：

> 物理生成、真实异构体验证、H1N1 和 regime guard 是硬骨头；TOP12、FUSE_KEEP1、AN2、SP 是可复用手术；精确阈值和四模型权重属于需要重新验证的 calibration。

---

## 二、为什么有了强 S19-H1P，仍留下 `+0.006～+0.018`

### 1. S19-H1P 是“更强的候选打分器”，不是完整解题器

S19-H1P 很强，但它同时受以下条件限制：

- 候选必须已经进入 Top-25/analog/VT 池；
- 查询谱的 adduct 最好已经正确；
- 它没有显式的“该原子环境缺失峰”负证据；
- 它没有同式结构组内的相对校准；
- 它不知道哪些分子属于 weak，是否应该完全弃权；
- 它不会自动扩大 analog 图；
- 它的分数经过 S2-v2、FLARE 等后续层后可能被抵消。

因此，S19-H1P 解决的是“给定题目和候选，谁更像”的横向识别能力；jnliang 缺失的是**输入修正、候选扩充、同式局部验证和作用域控制**。这些不是把 S19 再训大一点就会自动长出来的能力。

### 2. `+0.006` 的机械底盘

以下四项来自不同自由度，若在我们的路线上同样存在对应失败模式，可以形成保守的可回收空间：

| 杠杆 | 证据 | 本质 |
|---|---:|---|
| `TOP_NEIGHBOURS 8→12`，保持 `MIN_SCORE=0.5` | 在三个独立基线上各 `+0.001` | 扩真实候选，不降低质量门槛 |
| `GLACIER H1N1` | GL policy 约 `+0.001`；`MW>=450` held-out `+0.094 MRR` | 修 precursor/adduct 身份 |
| `FUSE_KEEP1 + same-formula slot fusion` | 约 `+0.001` | 在同公式组内利用相对物理证据，不跨公式污染 |
| `STRAT weak rollback` | `0.521→0.524`，受控实验 `+0.003` | 阻止 late reranker 破坏 weak 里本来就在 R1–4 的正确答案 |

这四项正好是 `.001 + .001 + .001 + .003 = .006`。  
但我不把它叫“无条件加法”：它必须在我们的路由上逐轴 A/B；它是**可回收空间**，不是公榜分数的代数承诺。

### 3. 从 `+0.006` 到 `+0.018` 的剩余来源

更高的一段来自：

- `FC + fresh ICE/GL` 链式增益约 `+0.003`；
- `6P All-Polarity` 约 `+0.002`；
- V9 单因子已经证明前向碎片 `0.497→0.501`；
- V10 在负离子/ICE-blind 区域补上正离子专家看不到的 forward signal；
- V11/SP524 补同式异构体与 weak analog 双验证。

这些收益不是线性相加，不能把 `0.009 + 0.003 + 0.002 + 0.004` 直接写到最终榜上。但从信息轴上看，它们与 S19-H1P 不重合。尤其我们的路线当前恰好是：

- 无 STRAT；
- 无 TOP12；
- 无 H1N1；
- 无 post-FC fresh same-formula fusion；
- 无负离子 forward；
- 无真实同式 isomer verifier；
- 无 weak 专属 SP。

所以 `+0.006～+0.018` 不是“幻想的上限”，而是已经由别的路线逐项演示、但还没进入我方管线的**结构性空缺**。

### 4. 我方的真实问题是“强 S19 被后续层部分抵消”

S12b/S19-v4 的问题不只是缺少 jnliang 的模块，而是现有模块可能互相打架：

- `S2-v2` 使用 stale frozen ICE/GL 特征；新的 fresh ICE/GL 如果再独立加权，会重复计票；
- `FLARE-v1/v2` 又在 R2–10 做 Safe Residual；如果新 fusion 也改 R2–25，就是第二次 residual；
- `exact_vt_tail_restore(4)` 无条件恢复 VT 尾部，和 SP524/T5 analog rescue 可能重复；
- `S2-v2` 的 SetMLP/108 维全局重排没有 weak 保护，可能把 S19 在 weak 上本来正确的 R1–4 改坏；
- 新 AN2 候选未必有旧的 frozen evidence，若用零值补齐，S2 会把“缺少证据”误读成“负证据”；
- `formula_consensus` 的 R1 解锁和后来 `FUSE_KEEP1` 的 R1 锁定必须分阶段理解，不能一开始就全锁。

所以，公开同为 `0.526` 很可能不是“我们的方法和 jnliang 等价”，而是 S19 的正收益与 S2/FLARE/vt 的部分负作用相互抵消。必须按 route 和 molecule 做误差账本，而不是继续调一个全局权重。

---

## 三、公开 `0.526` 自己的三大软肋

### 第一软肋：动作空间被 STRAT 和 `KEEP1` 夹得很窄

weak 占可见测试的 67.5%。STRAT 把 weak **完全回滚到 `submission_pre_overlay.csv`**，后面的 Formula Consensus、AN2、H1N1、fresh ICE/GL、same-formula fusion 全部不在 weak 上生效。也就是说，整条强 overlay 只服务最多 32.5% 的人群。

粗糙但有用的上界算术是：

- 要从 `.526` 到 `.545`，全局增加 `.019`；
- 如果 weak 完全不变，nonweak 平均需要增加约 `.019 / .325 = .0585`；
- 要到 `.575`，nonweak 平均需要增加约 `.049 / .325 = .151`。

这不是精确指标公式，但足以说明：**只靠 32.5% 人群里的 late reranker，很难把全局拉到 `.545` 以上。**

而且 Formula Consensus 之后所有物理融合都不碰 R1，只在 exact same formula 的 R2–25 之间重排。它意味着：

- R1 只有 Formula Consensus 一次纠错机会；
- 跨公式 challenger 无法通过物理专家被提升；
- 正确候选如果因候选池缺失而不存在，任何 V10/V11 都救不了；
- 正确候选若排在同组 R2，R1 锁死后最多改善后续 rank，无法完成最强提升。

这套设计精度很高，召回上限也明显。

### 第二软肋：底座仍把大量概率押在 V66AG、公式共识和库先验

jnliang 没有 S19-H1P、`0.35*long`、S2-v2，也没有我们那种跨 108 特征的全局集级重排。它的底座是 V66AG，之后是：

- 5 ppm 质量分；
- `formula_consensus`；
- `PubChemLite_docs`；
- 基于 inverse rank 的 `-log1p(i)` 先验。

这对已知自然产物很合理，但对以下情况天然弱：

- 新 scaffold；
- PubChemLite 文档很少的化合物；
- 分子式相同、库先验相近的真实异构体；
- 多 adduct、多极性、弱证据谱；
- 正确候选不在有限 analog/VT 图的分子。

我们不需要照搬这套库先验。S19-H1P + long + v80 本身就是通过更宽谱图表示提高底座；只要不被 FLARE/S2 的全局重排破坏，这是我们比 jnliang 更有希望突破 weak 上限的地方。

### 第三软肋：专家覆盖面和非合规 checkpoint

V10 的 14 个通道很强，但 neutral-loss gate 仍主要围绕 C/N/O 和有限离子化学；对 S/P/卤素丰富体系、复杂多 adduct、极低峰数谱的覆盖不是无限的。V11 的 242,829 个真实同式异构体很强，但要求 exact same formula、多谱输入、足够峰；覆盖率下降时，late fusion 会自动退化为 V66 或零证据。

更重要的是：四个 checkpoint 只有 CC0 元数据，没有 trainer/data manifest。它们**不能直接用于 prize-eligible final**。这意味着：

- 公开 `0.526` 不等于合法终稿 `0.526`；
- 无法排除未知训练数据或额外标签的影响；
- 无法独立复现；
- 不能把它们的输出当我们自研模型的伪标签。

V10/V11 应被视为架构蓝图，不是可部署资产。对我们来说，这反而是机会：只要用合法数据训练出同信息轴的自研版本，就能同时获得物理信号和合规性。

---

## 四、融合破局方案

核心原则只有一句：

> S19-H1P 保留为底座；jnliang 的物理专家只作为独立轴接入；所有后置重排只允许改变 formula/route 许可的 slot；任何原始证据只能被一个层消费一次。

### 1. 立即执行的 Quick-Win 管线

建议把最终链固定成下面的顺序，而不是继续在当前 S2/FLARE 后面叠模块：

```text
C = candidates(TOP_NEIGHBOURS=12, MIN_SCORE=0.5)
CORE = S19 Cell10
       + exact_vt_tail_restore
       + S2-v2（保持原定义）
       + FLARE（只执行一次）

SNAP = route_checkpoint(CORE)
       # weak 用可信快照，绝不能回滚到 V66

X = formula_consensus(SNAP,
                      w_spec=0.0,
                      lock_r1=False)      # 允许 R2–4 短暂超过 R1
X = AN2(X)                                # 新候选在这里进入
E = fresh_ICEBERG_GLACIER_H1N1(X)         # 必须重算
F = same_formula_rerank_multi(
        X, E,
        keep1=True,
        min_covered=2,
        tie_eps=1e-9)

FINAL = where(weak, SNAP, F)
FINAL = SP524(FINAL,
              weak=True,
              only_ranks=[2,3,5],
              exact_neutral_mass_offset_ppm=+1.5)
```

这里最重要的不是顺序本身，而是三个边界：

1. **weak 回滚到我们自己的 S19 可信快照，不回滚到 V66。**  
   jnliang 回滚到 V66 是因为它没有 S19；我们回滚掉 S19 等于自废武功。

2. **`lock_r1=False` 和 `KEEP1=True` 不是矛盾。**  
   Formula Consensus 阶段允许 R2–4 正常超过 R1；完成公式校准后，后续 AN2、物理融合、SP 才锁住新的 R1。

3. **S2-v2 和 FLARE 各执行一次，不能既作为 base 又再次作为 expert。**

### 2. 8.5 小时内的优先级

| 优先级 | 时间预算 | 动作 | 验收标准 |
|---|---:|---|---|
| P0 | 0–0.5h | 固定当前 `0.526` 输出；建立 `route × polarity × candidate-covered` 误差账本 | 可逐分子比较 S19、S2、FLARE 谁改对/改错 |
| P1 | 0.5–1.5h | `TOP_NEIGHBOURS=12`，保留 `MIN_SCORE=0.5`；重跑候选图 | 不只改列表，必须让 analog/AN2/SP 全部消费新候选 |
| P2 | 1.5–3.0h | 建立 `S19_SNAP`、`S2_SNAP`、`FLARE_SNAP` 三个可信快照，做 weak A/B | weak 选非负增量最高者，不硬编码 67.5% |
| P3 | 3.0–4.5h | Formula Consensus `w_spec=0` → AN2 → fresh H1N1 ICE/GL | 新候选证据覆盖率 100%；不得用旧证据补齐新候选 |
| P4 | 4.5–6.0h | same-formula R2–25 slot fusion，R1 后置冻结 | 每组的 `sum(lam)=1`；missing 是分布内 z=0，不是 raw 0 |
| P5 | 6.0–7.0h | STRAT 作用于 late overlays；SP524 只作用于 weak | 两项在 weak/nonweak 上分别看因果，不混成一个总分 |
| P6 | 7.0–8.5h | 拆掉 S2/FLARE/vt 的重复计票并做最终 A/B | 没有任何候选因两个 promotion 被重复抬两次 |

如果时间允许，把 `6P All-Polarity` 作为独立 route expert 接入负离子/双极性，但不要在主四项验证前预支它的 `+0.002`。

### 3. 防止双重计票的精确手术

#### S2-v2 不重训，但只拥有“历史证据”

保留原 S2-v2 输出和特征定义不变，不要在推理时把 fresh ICE/GL 硬塞进 108 维向量。这样做会同时破坏原模型的分布和造成双计票。

新 ICE/GL 只在后面进入 `rerank_multi`。如果担心 S2 已经消费旧证据，采用**残差证据**：

```text
fresh_residual = z(E_fresh) - z(E_stale)
```

- 对未换候选、未变 adduct 的分子，残差约等于 0；
- 对 AN2 新候选，旧证据不存在，必须用显式 `candidate_is_new=True`，不能用零值冒充“负证据”；
- 对 H1N1 确实改变了 precursor/profile 的分子，才让 residual 产生作用。

如果不想做 residual，就做最小消融：

- `S2-v2` 单跑；
- `S2-v2 + fresh ICE/GL fusion`；
- 如果增量不能稳定超过 S2 的自身波动，则 fresh ICE/GL 只用于 S2 未覆盖的候选，不参与普通候选的再次加权。

#### FLARE 降为 base residual，不再做第二遍 residual

FLARE 当前已经在 R2–10 作用。最安全的处理是：

- 把 FLARE 的最终排序作为 `SNAP` 的一部分；
- 后续物理融合只接受没有 FLARE 输出的独立专家；
- 禁止在最终 fusion 后再次跑一次 FLARE。

这样既保留 FLARE，又不会出现“S2 改一次、FLARE 改一次、fresh fusion 再改一次”的链式漂移。

#### AN2 和 SP 互斥，vt restore 降级为候选来源

- AN2 只在 nonweak，最高只插 Rank 2；
- SP 只在 weak，只动 Rank 2/3/5；
- 两者不能对同一 analog candidate 连续 promotion；
- `exact_vt_tail_restore(4)` 不应再直接改 rank，只保留为候选生成器或弱先验；
- 先确认 candidate 当前不在 R1，再允许 promotion；
- 同一候选在多轮排序中只能记录一次 `promotion_event`。

#### 用依赖 hash 强制失效旧缓存

每个证据键至少包含：

```text
molecule_id
candidate_structure_id
canonical_formula
candidate_set_hash
adduct
precursor_mz
polarity
CE_list
ranking_snapshot_hash
```

只要 Formula Consensus/AN2 改变候选集合或 precursor 处理，旧 ICE/GL/neural cache 全部失效。否则现场最常见的错误不是模型弱，而是**新候选配旧向量**。

### 4. S2-v2/FLARE 的 weak 处理

不要一上来把 weak 全砍成 S19-only。用三个快照做 route A/B：

- `S19_SNAP`：最大程度保护 S19-H1P；
- `S2_SNAP`：保留 S2 的全局增益；
- `FLARE_SNAP`：保留现有最终 residual。

对 weak 分别计算：

- R1 正确率；
- R2–5 oracle recovery；
- S2/FLARE 改对和改错的数量；
- 按 `library_max`、正负离子、adduct、MW 分层。

只有当某个快照在 weak 上稳定非负，才用它作为 weak 保护目标。默认策略应是：

> weak 保留最强可信底座；AN2、同式物理融合、全局 neural rerank 默认关闭；SP524 是唯一允许的 late rescue。

这既复制了 STRAT 的精髓，又没有丢掉 S19。

---

## 五、4080 上的自研核武器：不要训练“四个模仿品”，训练一个统一物理模型

### 1. 架构目标

建议叫它 `XPhys-Net`，18–24M 参数，一个共享 GINE+GPS/graph-attention 编码器，三类输出：

1. **Forward generative head**  
   从候选结构生成碎片离子与 neutral-loss 谱，覆盖 H 迁移、Na/K/NH4、H2O、CO、CO2、NH3 等，并把元素门扩展到 C/N/O/S/P/卤素，而不是只做 C/N/O。

2. **Inverse atom-peak head**  
   3 层双向 Peak→Atom / Atom→Peak：
   - Peak→Atom 验证存在的碎片能否由该原子环境解释；
   - Atom→Peak 判断应有峰是否缺失；
   - 利用 `prec_mz - peak_mz` 的 exact neutral mass 定位 lost substituent；
   - multi-CE、正负极性联合编码。

3. **Adduct/formula/uncertainty head**  
   预测 `[M+H]+`、`[M+Na]+`、`[M+NH4]+`、`[M-H2O+H]+` 等 ion bank 的似然、formula L1、质量误差和模型不确定性。H1N1 不再是硬编码规则，而是由模型选择 canonical spectrum，同时保留原 adduct 证据。

这比 V10/V11 更强的关键不在参数量，而在于：

- V10 只有 forward；
- V11 只有 inverse/isomer，且 no candidate-set attention；
- `XPhys-Net` 让 forward likelihood、atom-level missing evidence、adduct likelihood 共享候选结构表示；
- 同一证据的头不能同时被当成三个独立 expert 投票，除非在 OOF 上证明 residual 增量。

### 2. Zero-NIST、合规训练

只用比赛/host 已授权谱图、已有合法候选资产和规则生成数据：

- 不使用 NIST；
- 不使用 jnliang checkpoint；
- 不把 jnliang 预测当 pseudo-label；
- 不用候选池随机 negative 训练“train-vs-pool decoy shortcut”；
- 正样本用真实 measured spectrum-candidate 对；
- 同式负样本优先选真实 measured same-formula structural isomers；
- 训练/验证按 molecule、InChIKey、formula、scaffold 分组，禁止同一分子不同 CE 泄漏到验证集；
- 保存数据 license、SHA256、训练集 manifest、seed、配置、预处理版本。

### 3. 8.5h T4 训练预算

如果 `8.5h` 是硬上限，建议只训一个共享模型，不训四个独立模型：

- `0–0.75h`：缓存候选图、谱峰、formula/adduct map、训练清单；
- `0.75–4.5h`：联合预训练 forward generation + adduct/formula；
- `4.5–7.5h`：真实同式 isomer contrastive、atom-peak inverse、全局 calibration 微调；
- `7.5–8.5h`：formula-disjoint OOF、route 分层评估、打包。

4080 上可跑两个 seed 或更长 fine-tune；T4 上只跑单 seed + SWA/EMA，不做不现实的四模型全套。固定 32 或 48 个峰、M≤4 条谱、fp16、gradient checkpointing，先缓存图结构，避免 GPU 等 CPU 构图。

### 4. 模型接入标准

`XPhys-Net` 必须作为 **base expert** 或 **独立 same-formula expert** 接入，不能把它的三个 head 全部单独加进 fusion。

最低验收门槛：

- formula-disjoint OOF 上优于 S19-only；
- weak、nonweak 分别不显著倒退；
- 正离子、负离子、ICE/GL-covered、ICE/GL-blind 四个 cell 都有可解释增量；
- 对 `MW>=450`、multi-adduct、无 PubChemLite 文档、同式异构体子集单独报告；
- 只在加入后仍有 OOF residual gain 的头才进入最终加权。

---

## 最终判断

公开 `0.526` 的核心竞争力是：

> **物理信号足够新，作用范围足够窄，弱 regime 足够敢放弃。**

它卡在 `0.526` 也是同一原因：

> **weak 被整块保护、R1 后置冻结、跨公式不能动、同式融合只覆盖 R2–25，导致高精度但召回上限明显。**

我们最锋利的路线不是把 S19、S2、FLARE、V10/V11 一起加权，而是：

1. 先把 S19-H1P 固定成可信底座；
2. 用 TOP12 修候选召回；
3. 用 H1N1 修 precursor/adduct；
4. 用 fresh ICE/GL 和同式 slot fusion 修局部排序；
5. 用 STRAT 把 weak 从全局重排里隔离；
6. 用 SP524 只做 weak 的双验证高门槛救援；
7. 最后用一个自研 `XPhys-Net` 同时补 forward、bidirectional inverse 和 adduct uncertainty。

这样才能既拿到 jnliang 的物理护城河，又保留我们对它真正的优势：更强的 S19 底座、更宽的谱图表示和跨公式全局信息。真正的破局点不是把 `0.526` 的权重再调一次，而是**把它的“高精度弃权”嫁接到我们的“更强底座”上，并把弱人群从只能回滚变成可验证升级。**