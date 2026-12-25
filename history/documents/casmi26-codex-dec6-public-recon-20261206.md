全程只读完成；没有改文件、建文件、提交或推送 Kaggle。

先说总判断：**公开 notebook 的已验证上限是 0.526，和 S12b 打平，没有任何独立公开代码证明 >0.526；但真实 LB 的顶部已经到 0.575，公开代码和顶级榜之间仍有巨大断层。** 新的高价值方向不是继续微调 V66AG，而是：**新的谱图表示、全加合物/负离子前向模拟、同式异构体的集合式打分，以及真正新增的谱库候选。**

## 1. 公开 Notebook 的真实 Frontier 与 LB Ceiling

### 公开 Notebook 上限：0.526

`jnliang` 与 `ozertuu` 的 notebook 元数据标题不同，但 **39/39 个代码 cell 完全一致**，代码 SHA 都是 `aa50d367...`。所以这不是两个独立证据，而是同一个 0.526 工件：

- [jnliang 0.526 notebook](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/kernels/jnliang_casmi-e160-0524-strat-keep1-6p-h1n1/casmi-e160-0524-strat-keep1-6p-h1n1.ipynb:1)
- [代码完全相同的 ozertuu notebook](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/kernels/ozertuu_0-524-casmi26-dual-neural-physical-isomer/0-524-casmi26-dual-neural-physical-isomer.ipynb:1)

它确实不是普通的“0.524 改一行”。代码里真实存在的创新是：

1. **V66AG 候选底座不变**，只在最终 top-25 排序上动手。
2. **weak/restpos 保护**：`library_max < 0.825`、全正离子、且外部谱库未改 rank 1 的分子，整体回退到 `submission_pre_overlay.csv`。
3. **rank-1 强锁**：`FUSE_KEEP1=True`，同式异构体融合只重排 ranks 2–25。
4. **AN2 analog rank-2 insert**，只在最自信的一半 eligible analog 中做。
5. **6-family 正离子融合**：`ICEBERG .25 + GLACIER H1N1 .25 + V10 .22 + V9 .10 + V7 .16? + V11 .08`；源码中的正离子权重实际为 `[0.25,0.25,0.22,0.10,0.10,0.08]`。
6. **4-family 负离子/ICE+GL 盲区融合**：`[0.48,0.22,0.16,0.14]`，这是公开 0.524 底座没有覆盖的部分。
7. 新模型是 V10 forward-fragment GPS、V9 coalesced forward fragments、V7 cross-instrument physical attention、V11 multi-spectrum same-formula isomer cross-attention。

这些细节写在 notebook 顶部和压缩后的 cell 36 中；V11 数据侧只有权重和 inference kit，没有 trainer：[V11 metadata](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/ds_files/jnliang_casmi26-scorer-v11-isomercross/dataset-metadata.json:1)。

不过证据等级要说清楚：**0.526 是作者核验的 public LB 分数，不是我们独立重算；+0.002 小于 public split 上一次 rank 2→1 改变所对应的约 0.004。** 所以“真实 0.526”成立，但“统计上显著优于 0.524/S12b”并不成立。

### 其余“高分/高票”notebook 的真相

| Notebook / 资产 | 结论 |
|---|---|
| [lucifer19 IonWraith II](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/kernels/lucifer19_ionwraith-ii-leader-locked-isomer-fusion/ionwraith-ii-leader-locked-isomer-fusion.ipynb:1) | v1 锚点 **0.522**；v2 是 Omer 0.524 selective rerank 的迁移实验。notebook 自己写明 “V2 still needs its own score”。 |
| [mizeroluckygall group-aware reranking](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/kernels/mizeroluckygall_casmi26-group-aware-late-reranking-on-v66ag/casmi26-group-aware-late-reranking-on-v66ag.ipynb:1) | 基于 0.524 STRAT 的主要逻辑，新增弱组预计算、跳过弱组模拟、FCLC 和非弱组 leader correction；**没有可核验的高于 0.524 的 score receipt**。 |
| [rishabh skip-weak-sims](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/kernels/rishabhbafnaiiitd_casmi26-skip-weak-sims-guard-the-leader/casmi26-skip-weak-sims-guard-the-leader.ipynb:1) | 同样是“0.524 + 运行时优化 + FCLC”，没有新 LB 证据；最大价值是给 6P fusion 留出 T4 时间预算。 |
| [kozykappa beyond 0.524](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_refresh/kozykappa/casmi26-beyond-0-524-late-stage-rerank-tuning.ipynb:1) | 当前是 Variant E；同系列另外一份 guarded-overlay 文本明确记录当前类似“AN2 全局插入”只到 **0.522**，不是突破。 |
| [dariush public-chain dataset](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/dariushafshar_casmi26-notebook-chain-changes-and-scores/README.md:1) | 这是 11 月 26 日快照，最高只到 **0.509**；不能当当前 frontier，但非常适合做“哪些改动真的有效”的统计审计。 |
| `xuchentao`, `dn_insert`, `guarded_overlay`, `ice_lock`, `kz529` | 都是 V66AG/VT/ICE+GL/STRAT 家族，当前公开结果集中在 0.520–0.524。没有新的 0.527+ 证据。 |

### 真实 LB ceiling 远高于公开代码

[lb_top50.txt](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/lb_top50.txt:1) 显示：

- 前两名 **0.575**
- 第 10 名 **0.549**
- 19 个以上团队 **≥0.541**
- 用户说的 top-20 区间实际还包括并列 **0.540**
- 前 50 名全部 **≥0.532**

所以：

- **公开 notebook frontier = 0.526**
- **真实 LB 前排 = 0.540–0.575**
- 公开代码落后 top-50 至少 0.006，落后 top tier 0.014–0.049。
- 大约相当于 3.5–12 次 public 上的 rank-2→1 翻转，或 2–6 次 missed→rank-1 rescue。不是不可解释的魔法，但也不可能靠几个 V66 手调阈值补上。

## 2. 新模型与训练思路：什么真的新，什么已经覆盖

最严格的结论：**本次没有找到一个同时满足“现成权重 + 可复现训练代码 + 明确 Zero-NIST 审计”的新模型。**  
最接近的分别是 UltraMS（有权重、有许可，但训练/NIST链未完全闭环）和 Hukum forward model（完整训练代码、Zero-NIST，但还没有训练出的权重）。

评价最高的真实新架构如下。

### A. UltraMS U-head：本轮最高 ROI 的新表示

证据在：

- [EVIDENCE.md](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/develuse_casmi26-ultrams-evidence-20261206/EVIDENCE.md:1)
- [PREREGISTRATION.md](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/develuse_casmi26-ultrams-evidence-20261206/PREREGISTRATION.md:1)
- [head_config.json](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/develuse_casmi26-ultrams-evidence-20261206/head_config.json:1)
- [三面板统计](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/develuse_casmi26-ultrams-evidence-20261206/ums_pool_test.json:1)

机制：

- 冻结的 UltraMS 无监督谱图 Transformer，1024 维 embedding。
- 加 CAS9 meta 17 维后接谱图 head。
- 候选侧是 6,323 维 Morgan/MACCS/descriptor CAS9 molecule tower。
- 对称 InfoNCE + 0.3× Morgan-r2-4096 BCE auxiliary。
- 只在 competition train 的 fold-safe identities 上训练 head。

面板结果：

- NP-DEV：LR(RAW+U) 比 LR(RAW) **+0.0379**，90% CI 下界 **+0.0160**
- BLIND：**+0.1048**，下界 **+0.0937**
- FRESHDEV：**+0.0153**，但下界 **−0.0089**，并不显著
- U 被加到 CAS9 上仍有约 **+0.021–0.024**

两个重要反向证据：

1. 数据集卡中声称 FRESHDEV 的 90% CI 在 0 以上，但实际 JSON 是 `[-0.0089, +0.0405]`，这是 **元数据过度表述**。
2. 它的基础 V39s 只有 **0.385**，预测窗口 0.378–0.405。它是在弱底座上证明互补性，还没有证明能在 0.526 的六家族 ensemble 上产生边际收益。
3. 预训练语料没有对 dev 谱图做完整重叠审计，可能让 panel 偏乐观。

结论：**WORTH PROBING NOW**，但只能作为 S17/H1 之后的额外 scorer/feature family，不能直接替换现有 neural stack。

### B. Hukumjailer AllAdduct Forward MS2：最干净的负离子/全加合物思路

- [Forward MS2 notebook](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/kernels/hukumjailer_casmi26-forward-ms2-alladduct-fold0/casmi26-forward-ms2-alladduct-fold0.ipynb:1)

代码可见的创新很实在：

- 4,263-bit Count Multi-FP + 6-layer 2D GINE molecule tower。
- 同时预测两个 4,096-bin 分布：
  - fragment m/z grid，0.2 Da
  - precursor neutral-loss grid，专门捕获 `-H2O/-CO2/RDA/glycoside`
- `[M-H]-`, formate, Cl, acetate, `[2M-H]-`, Na/K/NH4 等全加合物条件。
- spectral entropy similarity + sqrt-intensity cosine。
- 同式异构体 `true + K decoys` contrastive margin。
- 明确执行 NIST row audit，`train.parquet` only，零外部权重。

缺陷也必须算进去：

1. notebook 没有任何 output、checkpoint、training log 或 MRR，只有代码和训练命令。
2. 条件里保留了 `is_tims` 特征。测试集 100% timsTOF，而 train 中 timsTOF 又与 Enveda-180 合成药库高度相关；这可能重演 Keith 代码中明确指出的 **instrument shortcut poisoning**。
3. 采样和标签平衡已经部分修正这一点，但没有消融证据。

结论：**STEAL THE IDEA / 可训练一条 Wave-11b 分支，但不能原样上主路径。** 最好的采用方式是把 negative/all-adduct dual-grid 作为第五个 forward family，先只作用于非弱/负离子组，并删除或消融 `is_tims`。

### C. jnliang V11 IsomerCrossPhys：0.526 的真实 scorer，但训练链不闭合

[V11 weights](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/ds_files/jnliang_casmi26-scorer-v11-isomercross/dataset-metadata.json:1) 包含：

- `best_validation_v11_isomercross.pt`
- `final_v11_isomercross.pt`
- inference kits
- 总计约 49.7 MB

架构是 12.3M 参数的多谱、同式异构体 cross-attention + GPS，在 0.526 notebook 中分别占：

- 正离子 fusion 权重 **0.08**
- 负离子/ICE+GL-blind fusion 权重 **0.14**

但数据集没有 trainer、training data manifest 或说明文件。Kaggle 数据集元数据写 CC0，不等于训练数据、NIST 来源和训练过程已审计。按照主办方对权重资格的口径，第三方 Kaggler 权重要同时有原始训练代码和允许的训练数据链路：[official prize eligibility ruling](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745072)。

结论：**STEAL THE IDEA；现有权重只适合实验性 replay，不能直接当中奖最终提交的必要组件。** 如果独立重训相同机制，价值很高。

### D. Keith Ver30 trainers：架构密度最高，但还不是可用资产

- [IsoCross-v1](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/keithtyser_casmi26-ver30-frontier-trainers-src/train_isocross_v1_set_isomer.py:5)
- [MIST-2026-v2](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/keithtyser_casmi26-ver30-frontier-trainers-src/train_mist2026_v2_multispec_gine.py:1)
- [FPNet-v9-v2](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/keithtyser_casmi26-ver30-frontier-trainers-src/train_fpnet_v9_v2_clean.py:1)
- [FIORA-v2](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/keithtyser_casmi26-ver30-frontier-trainers-src/train_fiora_v2_bondcleave.py:1)
- [zero leak helper](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/keithtyser_casmi26-ver30-frontier-trainers-src/ver30_common.py:2)

其中尤其有价值的机制：

- **IsoCross-v1**：把同一个 formula 下所有候选作为 permutation-equivariant set 一起打分，并把观测峰质量精确归属到候选原子/断裂。
- **MIST-v2 / FPNet-v9-v2**：仪器不变；18-scale exact-mass Fourier；20 个 pairwise neutral-loss attention bias；双极性/多 CE；same-formula hard negatives。
- **FIORA-v2**：4–7 元环的 2-bond cuts、two-step sequential fragmentation、元素门控中性丢失、K=3 hard-isomer ranking、SWA。

但：

- 只有 source，没有权重、训练日志或数值结果。
- dataset 页面 license 是 **Unknown**；文件头自称 MIT，但不能替代明确的授权。
- 从配置看训练成本高，最后一周不可能把四个模型全训练出来。

结论：**STEAL THE IDEA FOR WAVE 11–12，不作为现成模型采用。** 最适合借的是 IsoCross 的 set-isomer scorer 和 exact-mass atom attribution；不要重跑整个 Ver30 family。

### E. 其他模型的裁决

| 资产 | 判断 |
|---|---|
| [cherie RLite code](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/cherie01_casmi26-rlite-generation-code/README.md:1) | 严谨的双 engine ranker 特征/常数生成代码，但 README 明确写“not runnable as is”，training rows 和多个输入缺失。没有新的模型结构优势。**IGNORE FOR NOW.** |
| [iheng E033 meta-LGBM](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/iheng88_casmi26-e033-vt-meta-lgbm/e033_vt_meta_lgbm_metrics.json:1) | 16 个 rank/gap/agreement 特征，OOF MRR 0.911，external panels 0.591/0.704；但 `e30_gap1` 一个特征占主导，说明核心是 rank-gap 结构，不是独立新化学表示。**STEAL FEATURE DESIGN；WAVE 12 S2-v3 已基本覆盖。** |
| [prvsiyan v4](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/ds_files/prvsiyan_casmi26-fp-models-v4/dataset-metadata.json:1) | 4×~432 MB、6,930-bit FPNet；无 inference code、无 fold manifest、无 standalone score。现有 S17 已有 FPNet A/B/fold0 与 D2。**ALREADY COVERED / IGNORE.** |
| [sid0sid v13/v14](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/ds_files/sid0sid_casmi26-v14-assets/dataset-metadata.json:1) | 只有 `spec2fp` 权重和 `.pkl` ranker，无架构说明、无 inference code、无 score。**IGNORE.** |
| [Andreas ICEBERG package](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/ds_files/andreastoescher_casmi26-msp-iceberg-t4-v1/dataset-metadata.json:1) | 官方 ms-pred/MassSpecGym 模型，MIT，Zero-NIST；但 S12b/S17 的 attributed-v4g 已有同一 ICEBERG/GLACIER。**ALREADY COVERED.** |
| [MrCyril E112](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/ds_files/mrcyrilgoud_casmi-cyril-e112-model/dataset-metadata.json:1) | fingerprint-decoy ranker + analog search + PubChem prior + tautomer dedup，本质上又是 V66AG 家族。没有独立 score/benchmark。**ALREADY COVERED.** |

## 3. 外部谱库审计：Zero-NIST、许可和冗余度

官方规则允许公开、等价可获取的外部数据，包括非商业许可；但 NIST 和 NIST-derived 数据仍被明确禁止：[Competition Rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules)，[Host NIST clarification](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330)。

先纠正一个当前实现事实：S17 的 active Stage-7 overlay 主要读取：

- Source A：`taeyangg4/casmi26-extlib-gnps-full`
- Source B：`samartalwar/...massbankharmonized`
- Source C：`ENABLE_EXTLIB2=False`

[`external_reference_spectra/external_delta.parquet`](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-knowledge-table/external_reference_spectra/external_delta.parquet) 虽然随知识表挂载，但当前 Stage-7 代码没有可见地读取它。S17 配置可在 [S17 notebook](/root/autodl-tmp/enveda-casmi-2026/notebooks/submission/candidate-s17-v10-s12b-long-d2-dnx/casmi26-s17-v10-s12b-long-d2-dnx.ipynb:1) 中核对。

### GNPS Community CC0

[metadata](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/ds_files/aryanawasthiteykik_casmi26-gnps-community-cc0/dataset-metadata.json:1)：

- **506,939 spectra / 59,039 structures**
- 62 个直接贡献 GNPS libraries
- 明确删除 `GNPS-NIST14-MATCHES`
- CC0 1.0
- 不包含 MassBank/MoNA/HMDB/ReSpect 等 imported collections

与现有 extlib 相比：

- `extlib-gnps-full` 总计 **198,581 spectra / 147,414 structures**
- 其中 **194,652** 行来自 GNPS `MULTIPLEX-SYNTHESIS-LIBRARY-ALL`
- 只有 **3,929** 行来自其他 GNPS/MassBank/MoNA 等混合来源

因此 GNPS Community 的 506k 不是 extlib 的简单副本；大量 direct GNPS collections 是 extlib 没有覆盖的。但它也包含大量合成药库和 Orbitrap 谱，而 CASMI hidden test 是生物提取物天然产物。并且 training 中已有 220,849 个 GNPS 谱、45,750 个 GNPS 结构，所以最终真正新增的天然产物结构会远小于 59k。

结论：**Zero-NIST：是。许可：是。结构级非冗余：是。真实 Class-1 recall 升级：合理的候选，但尚未证明。**

### Enveda-180 not-in-train

[metadata](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/ds_files/aryanawasthiteykik_casmi26-e180-not-in-train/dataset-metadata.json:1)：

- **14,471 spectra / 3,719 structures**
- 全部不在 competition train 中
- Bruker timsTOF，和测试仪器一致
- CC BY 4.0
- Zenodo 原版被 host 明确允许使用：[host confirmation](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743569)

它不是 NIST，许可和冗余都干净。但化学空间是 **drug-like synthetic screening compounds**，hidden test 是 biological-extract natural products。它更适合：

- 做 honest timsTOF domain validation
- 做 instrument-invariant pretraining
- 审计模型是否学到“timsTOF = Enveda 合成药” shortcut

它不适合作为天然产物 Class-1 reference library。

结论：**保留为 dev/domain panel，不是 Class-1 recall 升级。**

### develuse own-extclean-primary

[manifest](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/ds_files/develuse_casmi26-own-extclean-primary/dataset-metadata.json:1)：

- 589,203 rows，152,847 identities
- MassBank 2026.11 + GNPS MULTIPLEX MGF
- NIST-free
- 只保留 CC0 / CC BY / CC BY-SA / dl-de/by
- training-usable：556,424 rows / 147,308 identities

但是 extlib 已有 147,414 个 structures，而 own-extclean 的 training-usable identities 是 147,308；两者几乎同量级。它不是精确 overlap 证明，但强烈提示 **identity 级高度冗余**，主要新增的是同一结构的更多谱图变体和新版 MassBank 记录。

此外它过滤掉了 competition 已允许的 NC 谱，因此比比赛规则更保守，并不是“最大许可集合”。

结论：**Zero-NIST / 许可干净，但主体已覆盖；低边际价值。不是优先 Class-1 升级。**

### Knowledge-table external_reference_spectra

实际数据核查：[external_delta.parquet](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-knowledge-table/external_reference_spectra/external_delta.parquet) 和 [LICENCES.md](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-knowledge-table/external_reference_spectra/LICENCES.md:1)：

- 1,384 records
- 782 scorer keys
- MassBank 403、MoNA 543、GNPS 438
- 只有 110 个结构没有 training spectrum
- 许可为 CC0/CC BY 混合

它很小，而且当前没有进入 S17 active overlay。结论：**ALREADY COVERED / MINOR**，不能算新的 recall 杠杆。

最后，`taeyangg4` extlib 本身含 **117 行 GNPS-NIST14-MATCHES**，S17 在运行时将它们过滤掉。不要把“数据集文件内存在 NIST-match 行”误读成“active 模型使用了 NIST”；但也不要把整个 extlib 文件直接标成 Zero-NIST。

## 4. 0.524 公开 crowd 与 0.541–0.575 top tier 的差距

### 榜面事实

0.526 到 top 20 的 0.540 是 +0.014；到 0.575 是 +0.049。public split 约 124 个分子：

- 一次 rank-2→rank-1 ≈ +0.004
- 一次 missed→rank-1 ≈ +0.008
- 所以 top tier 只比我们多解决了大致 **2–6 个完全漏掉的分子**，或 **4–12 个 rank-2/3 排序错误**。

这是真实但可追的差距，不是必须发明一套全新竞赛。

### 公开改动已经严重饱和

[dariush chain](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/dariushafshar_casmi26-notebook-chain-changes-and-scores/versions.csv:1) 显示 0.50–0.509 时代真正有效的增量主要是：

- virtual natural-product tier
- APRIOR / UNIQ / NPX / E180X
- dual-mode mass sync
- external-library rescue
- FRNet/P5 tail
- selective late-stage protection

而不是调 neural weight。`dariush` 的 [README](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/dariushafshar_casmi26-notebook-chain-changes-and-scores/README.md:1) 还显示：public 约 124 个分子，score 的 0.001 级变化经常只是一两个尾部事件或 rerun variance。相同代码分组里最大 score spread 达 0.006；同一个 PubChemLite 改动在不同底座上一组 +0.004、另一组 −0.003。

### 最可能真正拉开 top 20 的五件事

1. **timsTOF 域适配，不是 instrument embedding。**  
   [forensic summary](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/pablodiegoo_casmi26-forensic-shift-and-difficulty-priors/casmi26_train_vs_test_shift_summary.csv:1) 显示 test 100% timsTOF，train 只有 45.5%。Keith 代码更直接记录：显式 instrument embedding 会造成 timsTOF↔Enveda-180 合成药的 shortcut，约 **−0.0301 MRR**。所以 top model 更可能在“去掉 instrument id、保留物理 CE/adduct/precursor 条件”的方向。

2. **同式异构体集合式打分，而不是每个 candidate 独立打分。**  
   Keith IsoCross 文件头声称 **97.1% 的 same-formula rank 2–5 misses（R9 中 67/69）** 是主要瓶颈，并记录独立单候选 scorer 的 false-override 达 33–47%。这正好解释了为什么 0.524 crowd 一直卡住：候选已经在 top-5，但模型不会相对比较一组 isomer。

3. **负离子/全加合物盲区。**  
   Hukum 的类别采样是 `50% negative + 20% Na/K + 20% NP-positive + 10% other positive`。S17 当前 public 0.526 新模型确实补了负离子权重，但公开 0.524 底座没有。top 20 很可能在负离子、formate、Na/K、multi-adduct 上用了专门模型。

4. **分层路由，而不是全局 rerank。**  
   [difficulty strata](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/pablodiegoo_casmi26-forensic-shift-and-difficulty-priors/casmi26_difficulty_strata_summary.csv:1)：
   - dual-mode rich：24.25%
   - single-mode ramped：49%
   - single-mode multi-spec：13%
   - single-spectrum fragile：13.75%
   
   同时 97% 的 400-molecule sample 在 multi-adduct molecule 上 mass spread ≤3 ppm，91.9% multi-adduct 子集也在 3 ppm 内。top 团队应更可能按 `dual-mode / weak / single-spectrum / CE-ramp / adduct coverage` 分别调用模型，而不是再全局加一个权重。

5. **候选覆盖仍然重要，但已经不是“只加 PubChem”。**  
   Public crowd 已有 105M PubChem、47.7M VT、COCONUT/Analog；仅扩大同一池子收益很低。真正的 recall 差分更可能在：
   - 新 direct GNPS libraries
   - sugar/acyl/analog-specific generation
   - all-adduct fragments
   - 只是单谱、单 mode 的脆弱分子

### 不应从 top gap 得出的结论

- 没有证据说 top teams 用了 NIST；公开规则明确禁止。
- 0.575 的 outsider 也不能仅凭分数判为泄漏；可能只是模型/候选覆盖更强或 public split 上更幸运。
- 不能因为 `UltraMS` 面板提升很大就直接加；它的 base 只有 0.385，且与现有 6-family 可能高度重叠。

## 5. 最终 Ranked Shortlist

| 排名 | 发现 | 裁决 | 第一步 / Kill 标准 |
|---:|---|---|---|
| **1** | **UltraMS U-head** | **WORTH PROBING NOW** | 固定 S17 candidate universe，只增加 U scorer，按 identity/scaffold 做 paired bootstrap。若 Outer MRR `<+0.002`、与 Long/H1 的 within-query Spearman `>0.88–0.92`，或 T4 超时，KILL。 |
| **2** | **GNPS Community CC0 506k** | **WORTH PROBING NOW** | 加入现有 TAU/4-peak/mass-gated external overlay，优先 natural-product direct libraries。若 500 molf 中 `<5 net truth@25 recoveries`、或 false promotion 明显、或只在 synthetic GNPS 子库有贡献，KILL。 |
| **3** | **Hukum AllAdduct Forward MS2** | **STEAL THE IDEA FOR WAVE 11–12** | 先删 `is_tims` 或做 shortcut ablation；只训 fold0，测试 negative/Na/K/weak 组。若同式 MRR 不高于现有 FIORA/ICE/GL，或 private NP 子组退化，KILL。 |
| **4** | **jnliang V11 IsomerCross** | **STEAL / CONDITIONAL PROBE** | 现成权重可做离线 Top-25 rerank，但不能直接进最终合规路径；若确有增量，用自己的训练代码重建。若与 V10/FIORA/ICE+GL 相关性过高或单族贡献 `<+0.002`，KILL。 |
| **5** | **Keith IsoCross/MIST exact-mass ideas** | **STEAL THE IDEA ONLY** | 只借 set-isomer attention、exact-mass Fourier、peak-to-atom attribution、pairwise neutral-loss bias；不复制整套代码。没有权重、license 仍未澄清，当前不直接运行。 |

### 建议放进更高优先级的内部资产

- **iheng E033 rank/gap meta-LGBM**：机制值得采用，但 Wave-12 的 S2-v3/H4s 已经覆盖同一思路，不需要再把它的五份 6,930/e30/e31 模型权重接进主路径。
- **Pablo forensic priors**：不是模型，但对分层路由非常有用；尤其 timsTOF、dual-mode mass sync、single-spectrum fragile。
- **Dariush chain dataset**：高价值诊断表，不是要提交的模型。

### Ignore List

- **`develuse/casmi26-own-extclean-primary`**：许可与 NIST 干净，但与 extlib 的 147k identities 高度同量级，主要是谱图变体冗余；不是优先 Class-1 升级。
- **`aryanawasthiteykik/casmi26-e180-not-in-train`**：保留为 timsTOF validation/domain check，不作为天然产物 reference library。
- **`prvsiyan v4`、`sid0sid v13/v14`**：权重多、说明少、训练链不闭合，且对 H1-MultiFP 没有明确新 target space。
- **`andreastoescher msp-iceberg`**：干净但已经覆盖。
- **`mrcyril E112`**：analog + PubChem ranker，与现有 V66AG 家族重叠。
- **`cherie RLite`**：代码严谨但不可直接复现，缺私有 row datasets 和输入。
- **`kz529 DreamFuse`、`mizer`、`rishabh`、`kozy` current variants、`lucifer` v2**：都是 V66/ICE+GL/STRAT 家族的新实验，当前没有一手高于 0.524/0.526 的 score receipt。
- **`listenj v5fix`**：0.511+ 系谱，已有更多新信号被 S17 覆盖。

**一句话决策：** 如果只做一件事，选 **UltraMS 作为新 neural family 的离线增量实验**；如果做第二件，加入 **GNPS CC0 做高精度 Class-1 overlay**；Wave-11b/12 的真正“新模型”应优先学习 **Hukum 的 all-adduct dual-grid** 和 **IsoCross 的 same-formula set scorer**，而不是再造一个 V66AG late-rerank 变体。