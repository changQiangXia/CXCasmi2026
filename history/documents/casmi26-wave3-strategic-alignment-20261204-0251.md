# CASMI 2026 Wave-3 战略对齐与上分蓝图（持久化记录）

- **记录时间**: `2026-12-04 02:51+08`（用户睡眠前最终确认并授权执行）
- **最后更新**: `2026-12-04 06:10+08`（全部 5 发提交圆满完成，今日额度 5/5 全部用完并验真）
- **竞赛**: `enveda-CASMI26-molecule-id-mass-spectra`（Top-25 MRR，Entry/Merger 截止 `2026-12-07 23:59 UTC`，最终提交截止 `2026-12-14 23:59 UTC`）
- **当前 Leaderboard 参考**: `#1 = 0.573`, `#10 = 0.541`, Gold (`#20`) = `0.536`, Public 最高公开线 = `0.521`（`kozykappa` / `koushikrudra`）

---

## 0. 已确认决策与授权边界

1. **三项用户核心决策**:
   - **决策 1**：确认将本次 9 点深度讨论持久化保存至 `documents/` 并附时间戳。
   - **决策 2**：采纳 Wave 3.1 → 3.2 → 3.3 递进式路线，严格遵循「不劣化吸收优势 + 防 CV 升 LB 降 + <9h 安全运行」铁律。
   - **决策 3**：额外公开数据集（如 `qwertykeypadapple/casmi26-lotus-candidates`、`nakhun/casmi26-extlib2`、`prvsiyan/casmi26-self-trained-scorer-seeds`）暂不等待官方合规回复，可先行验证与使用；**仍严禁任何 NIST 数据或 NIST 权重**。
2. **线上提交与今日额度安排**:
   - 对照锚点 `59313169`（`control-public-0521`，克隆自 `kozykappa 0.521`）：已 `COMPLETE` 并提交，等待 Hidden-Test 出分。
   - 今日剩余 4 发额度分配：
     - 第 1、2 发：`S1-v2`（`intoxicatinglips/casmi26-s1-v2-pure-ms2`）与 `S2-v2`（`intoxicatinglips/casmi26-s2-v2-dreams-apex`）已在 Kaggle T4 运行，由 `scripts/watch_and_submit_v2.py` 自动验收 `000-candidate-receipt.json`（`status=="applied" && rows==400`）后提交。
     - 第 3、4 发：按本蓝图孵化两支更强的 Wave-3 候选（`S3-v3` 与 `S4-v3`），线上运行验证回执无误后全部提交。
3. **训练止损铁律（Fail-Fast）**:
   - 所有训练任务全程监控；一旦发现苗头不对（loss 震荡、单折指标不如旧版、过拟合或退化）**立刻中止、诊断并改进后重训**；若反复 2–3 次仍无明显突破，**果断彻底放弃该训练路线**，将时间投入高 ROI 环节。

---

## 1. 九大核心问题的实证分析与结论

### Q1. 从 Skill 与跨领域前沿论文可迁移的经验
- **Skill 实证迁移（`kaggle-score-climb` / Eedi 排名检索案例 / Metric Arbitrage）**：
  - **Retrieve-Rerank 召回优先于微调精排**：如果真实分子掉出 Top-25，任何精排都是 0 分。当前上游在 `submission_before_vt.csv` / `submission_before_agree.csv` / `vt_lists.json` / `analog_cands.json` 丢弃了大量候选，**Top-100 上游召回救援（Recall Rescue）**是直接解锁 Recall@25 天花板的核心武器。
  - **Metric-Aligned Objective（LambdaRank / ListMLE + Soft-MRR / Top-10 Fréchet）**：MRR 对 Rank 1–3 权重占 `>70%`，同时要保护 Rank 6–25 尾部不乱序（已验证 `Top-10 Fréchet + Tail-Lock(11-25)` 将 `Sp(6-25)` 从 `0.155` 拉回到 `0.990`）。
  - **Strict Metric-Key Deduplication**：CASMI 2026 评测将 SMILES 经 RDKit 去立体化学、去互变异构后映射到 `InChIKey[:14]`（2D 连通性键）。任何重复键都在浪费 Top-25 宝贵槽位，必须用与官方一致的 RDKit 2026.03.3 `RemoveStereo -> TautomerCanonicalize -> InChIKey[:14]` 做去重并回填后续候选。
- **跨领域前沿论文可迁移思路**：
  - **Multi-Instance Set-Attention（MIL / PointNet / Set Transformer）**：同一未知分子常有 `2–16` 张不同碰撞能量/极性/加合物谱图；简单平均会淹没高信噪比谱图，而 **Per-Molecule Multi-Spectrum Set-Attention** 能按 `(CE, BPI, spectral entropy, polarity, adduct)` 自适应加权并做跨极性融合。
  - **Hard-Negative Mining + Two-Stage Isobaric Curriculum（DPR / CLIP / InfoNCE）**：先全局 + 25% 同质量难负例训练表征，再以低学习率做 **同质量窗口（`±0.05 Da`）纯异构体对比微调**，直接瞄准竞赛核心瓶颈（同分异构体排序）。
  - **Test-Time Cross-Query Transductive / Gallery Calibration（Re-ID / Image Retrieval）**：多加合物/跨极性一致性检验与候选池内 z-score 退化修复（`N_isomer == 2` 时 z-score 恒等 `±1` 失真）。

### Q2. 手头数据资产的未挖掘金矿（数据侧做到极致）
对 `train.parquet`（`2.69M` 谱图）与 `enveda-np-examples` 深度审计发现四大金矿：
1. **海量非 NIST 高质量天然产物与负离子库**：
   - `enveda-180`（1,153,785 谱 / 182,941 分子，23% 负离子，与测试集同为 timsTOF）
   - `pluskal_ms2`（527,581 谱 / 46,821 分子，**39.4% 负离子**）
   - `riken`（347,171 谱 / 15,892 植物天然产物，中位 m/z 399）
   - `gnps`（220,849 谱 / 45,750 天然产物）
   - `massbank`（101.7k，33% 负离子）、`mona`（92.4k，25% 负离子）、`spectraverse`（50.9k，**中位 m/z 748.5 大分子天然产物**）、`msdial`（40.8k，**41.8% 负离子**）。
2. **此前漏掉的 350,000+ 二聚体/特殊加合物谱图**：
   - `[2M+Na]+`（190,033）、`[2M+H]+`（92,041）、`[2M-H]-`（56,172）、`[M+C2H4O2-H]-`（7,436）、`[M]+`（8,818）、`[M+2H]2+`（1,717）。二聚体中性质量为 `(prec - offset) / 2`，纳入后能显著提升复杂天然产物的检索和对比学习覆盖。
3. **跨极性双模式物理信号（`enveda-np-examples` 实证）**：
   - 真实天然产物样本中 **`52.0%` 同时具有正负离子双模式**，**`64.0%` 具有 `≥2` 种加合物**，平均每分子 `4.74` 张谱图。
   - **正/负离子 BPI 强度比（`log(pos_BPI / neg_BPI)`）与加合物出现模式**直接暴露分子的酸碱官能团（羧基/酚羟基偏向 `[M-H]-` 与甲酸/乙酸加合物；胺基/生物碱偏向 `[M+H]+`；糖苷/聚酮/多羟基极易形成 `[M+Na]+` 与 `[2M+Na]+`）。这是完全独立于 MS2 碎片的**零泄漏物理先验**！
4. **本地评测基准的短板修复**：
   - `Cohort B`（120 分子，仅 14 个非 Rank-1，且为合成/商品目录分子，`LOTUS bio_origin` 中位数 `0.0000`）样本量太小且与真实天然产物测试域存在偏差。
   - **必须构建 `Cohort-NP1500`**：1,500 个严格 MSG-disjoint & Cohort-B-disjoint 的真实天然产物分子，匹配真实 `±10 ppm` 同分异构体/同质量候选池（MRR 难度对齐 `0.50–0.65`），让元排序器、阈值校准、生物先验门控与融合权重在同构高难域上无过拟合地学习。

### Q3. 算法侧可借鉴的升级思路
1. **`DreaMS-MSAlign v3`（多谱图 Set-Attention + 双流分子编码 + 二阶段同质量难负例微调）**：
   - 从单谱均值池化升级为 `Set-Attention(K<=8)` 跨谱/跨极性注意力池化；
   - 输入补齐 `CE`、`log_bpi`、谱图熵、20 类加合物（含二聚体）；
   - 分子塔升级为 `Morgan2/3 + RDKit Topological Torsion + MACCS + 16 维理化/SMARTS 特征` 双流残差门控 MLP；
   - 两阶段课程学习：Stage 1 混合批次（25% 同质量 + 75% 全局）→ Stage 2 纯同质量窗口（`±0.05 Da`）难负例精调。
2. **多家族正交融合（Clark-1961 多样性）**：
   - 保留 `S3-v3`（公共 `0.521` 超集 + MS2 门控生物先验 + DreaMS v3/v2 + 解锁 FRNet + Top-100 召回救援）与 `S4-v3`（**零生物先验纯 MS2 多模态堡垒** + Adduct/BPI-SMARTS 物理 + 三家族 Fréchet 融合）形成强互补与 Private LB 防抖动双保险。

### Q4. 深度解剖 `0.521` 为何线上实证高分（且为何在 Cohort B 上掉点）
对 `kozykappa 0.521` 与 `koushikrudra 0.521` 逐 Cell 源码 Diff 揭示：
1. **真正有效的新增能力**：
   - `kozykappa`：**AS355 GLACIER `[M+Na]+` 专门评分**（天然产物中大量钠加合物受益）+ **Cell 35 `formula_consensus` 同分子式内重排**；
   - `koushikrudra`：**H1N1 proxy 光谱覆盖**（补救缺失/低质量直接匹配）+ **Cell 32/33 `analog_cands.json` Top-5 SMILES 导出** + **Cell 36 `N34-A` Class-3 Analog Rank-2 插入**。
2. **`0.521` 在 Cohort B 掉 `-0.018` 的根因与可修复缺陷**：
   - 原因一：`Cohort B` 是合成目录库（`bio_origin` 中位数 0），放大了公开版 `1.10*docs` 生物先验在非天然产物上的误伤；
   - 原因二：**2-异构体 z-score 退化 Bug**（当同分子式只有 2 个候选时，标准差标准化强行输出 `+1 / -1`，放大噪声）；
   - 原因三：**无 MS2 门控的线性生物先验叠加**（当 MS2 已经明确区分真假异构体时，盲目加生物先验会把真分子拉下 Rank 1）。
   - **正确做法**：完整吸收 `AS355` + `H1N1` + `Top-5 Analog SMILES` 优势，修复 2-异构体 z-score 退化，并将盲目先验升级为**在 `Cohort-NP1500` 上标定的 MS2-Gated Bio-Prior**。

### Q5. 模型集成与 9 小时（Hard Limit）运行安全
- 实测基准 `control-public-0521` 在 Kaggle Commit（400 样本）耗时 `47m 52s`；按隐测试集规模放大，Commit 阶段总耗时必须压在 **`<= 55–65 min`**，整套 hidden-test 推理严格控制在 **`<= 6.5h`**（并内置 `7.25h` 硬墙熔断，超时自动 fail-closed 回退已落盘高质量基线）。
- **推理加速设计**：
  - `DreaMS` 骨干仅对测试谱图前向一次（`float32`，~15 秒），5 折 `DreaMS-MSAlign` 轻量 MLP 头部推理仅需数秒；
  - 分子指纹计算对唯一 SMILES 去重缓存（`lru_cache` / 批量去重）；
  - 扩展 `FRNet` 仅计算 Rank 1–25 + Top-100 救援候选中的增量唯一 SMILES，避免重复推理。

### Q6. 尚未尝试的高价值数据增强手段
1. **Spectrum-Subset Dropout（多谱子集随机采样增强）**：对拥有 `m` 张谱图的训练分子，每 epoch 随机采样 `1..min(m, 8)` 张谱图，并以一定概率随机丢弃某一种极性，使 Set-Attention 同时精通单谱与多谱推理。
2. **MS2 Peak-Level 物理增强（用于谱图/表征鲁棒性）**：
   - 强度抖动（log-normal 乘法噪声）、低强度峰随机丢弃（模拟 timsTOF 不同检测限）、极微小 m/z 漂移（`±5 ppm` 高斯抖动）；
   - 在 embedding 层配合轻量 feature dropout (`0.18`) 与 cosine temperature 自适应退火。

### Q7. 输出侧精细后处理（尚未做到极致的细节）
1. **严格官方口径 `metric_key` 去重与回填**：基于 RDKit `2026.03.3` `RemoveStereo -> TautomerCanonicalize -> InChIKey[:14]` 去除重复连通性异构体，并用后续候选（Top-26..100）顺位补齐 25 槽位，杜绝槽位浪费。
2. **Top-100 上游召回救援（Recall Rescue）**：从 `submission_before_vt.csv` / `submission_before_agree.csv` / `vt_lists.json` / `analog_cands.json` 收集被上游过滤掉的候选，由 `DreaMS v3/v2 + 解锁 FRNet + Adduct-SMARTS` 联合打分；仅当高置信度超过当前 Rank-25（或 Rank-10 阈值）时安全插入。
3. **平滑连续门控 + 自适应 Fréchet 锚定**：
   - 将硬切阈值（如 `library_max >= 0.90`）升级为在 `Cohort-NP1500` 上交叉验证寻优的平滑 Sigmoid/分段信任门控；
   - 保持 Rank 11–25 高保真尾部锚定（`Sp(6-25) >= 0.92`），同时允许 Top-100 真正高置信救援候选突破尾部进入 Top-25。
4. **双验证 Class-3 Analog 救援（`N34-A` 升级版）**：必须同时满足 `spectral_analog_score` 与 `DreaMS/FRNet` 双向 MS2 验证，才允许插入 Rank 2/3，杜绝低质类比污染 Rank 1。

### Q8. 公开区分数上升轨迹的规律总结
公开区从 `0.48x → 0.502 → 0.517 → 0.521` 的跃迁呈现出非常清晰的四阶段规律：
1. **阶段 1（库匹配 + 候选池扩大）**：解决 Recall@25 覆盖（+0.03+ 巨幅提升）；
2. **阶段 2（多引擎 MS2 融合：`main + prefusion + engine2 + FRNet`）**：解决碎片解释能力；
3. **阶段 3（加合物特化 + 代理覆盖：`AS355 [M+Na]+` + `H1N1 proxy` + `N34-A Analog`）**：补齐公开管线的盲区样本；
4. **阶段 4（走向 `0.536+` 金牌区的真正壁垒）**：公开区所有方案的共同天花板是**缺乏高质量零-NIST 跨模态神经表征（`DreaMS`）、忽略多谱图/双极性物理、且仅在极小样本上手调线性权重**。这正是我们 `DreaMS-MSAlign v2/v3` + `Cohort-NP1500` + `Adduct/BPI-SMARTS` + `Top-100 Rescue` 能够实现**跨代碾压**的结构性机会！

### Q9. 已有提升中尚未做到极致的环节（逐项清查）
| 已有环节 | 当前状态（v2） | 未做到极致之处 | Wave-3 精进方案 |
| :--- | :--- | :--- | :--- |
| 局部验证与元训练样本 | `Cohort B` 120 分子（仅 14 非 Rank-1） | 样本太小、易过拟合、合成库偏置 | 构建 `Cohort-NP1500`（1,500 真实天然产物，MSG-disjoint，MRR ~ 0.55） |
| 阈值设定 | `guard_tau=0.90`、Fréchet `0.35/0.65`、Top-10 截断凭经验 | 未在同构高难域上 OOF 网格/贝叶斯寻优 | 在 `Cohort-NP1500 + Cohort B` 联合 OOF 寻优门控、温度与融合权重 |
| `DreaMS-MSAlign` 池化 | 单谱预测后等权平均 | 丢弃 CE/BPI/熵/极性差异与 350k 二聚体加合物 | `v3` Multi-Spectrum Set-Attention + 20 加合物 + Spectrum-Subset Dropout + 同质量微调（Fail-Fast） |
| 上游底座选择 | `S1/S2-v2` 挂在 `0.517` 底座 | 未完整吸收 `kozykappa 0.521` 的 `AS355 [M+Na]+` 与 `H1N1` | `S3-v3` 升级为 `0.521` 修复超集底座，`S4-v3` 保持零先验纯 MS2 多模态堡垒 |
| 候选去重与召回 | 仅重排已有 Top-25 | 存在互变异构/立体异构重复占位 & 上游丢弃真分子 | `RDKit metric_key` 严格去重回填 + Top-100 上游召回救援 |

---

## 2. Wave-3 夜间执行路线与验收门槛

1. **Wave 3.1（Codex `WO-05` 并行）**：
   - 构建 `experiments/clean-eval-v2/cohort_np1500.parquet`（1,500 MSG-disjoint 天然产物 + 真实 `±10 ppm` 候选池 + 严格 OOF `DreaMS v2` + `FRNet` + `frag_*` + `bio-prior`）；
   - 实现 `src/adduct_physics.py`（含二聚体中性质量 + `log(pos_BPI/neg_BPI)` + 加合物×SMARTS 匹配特征）与 `src/metric_key_dedup.py`（严格 `InChIKey[:14]` 去重回填）+ 完整 `unittest`。
2. **Wave 3.2（Antigravity RTX 4080，严格 Fail-Fast）**：
   - 训练 `DreaMS-MSAlign v3` **Fold 0 先行验证**：必须同时在 `Cohort B DISJ`（超越 v2 Fold-0 的 `AUC 0.8477 / MRR 0.5186`）与 `Cohort-NP1500 Fold-0` 上明确胜出；
   - 若 2 次诊断修正仍不优于 v2，**立即彻底放弃 v3**，保底强壮的 5 折 v2 并转向高收益的候选特征/第二家族/集成精排。
3. **Wave 3.3（孵化两支最强互补候选 `S3-v3` & `S4-v3` 并提交）**：
   - **`S3-v3`（`casmi26-s3-v3-super0521-dreams`）**：`0.521`（AS355+H1N1+修复 2-isomer tie）超集 + Top-100 召回救援 + 5 折 `DreaMS v3/v2` + 解锁 `FRNet` + `Adduct-SMARTS` 物理 + `Cohort-NP1500` 标定 MS2 门控生物先验 + 严格 `metric_key` 去重回填；
   - **`S4-v3`（`casmi26-s4-v3-pure-ms2-fortress`）**：**零生物先验**纯 MS2 多模态堡垒（5 折 `DreaMS v3/v2` + 解锁 `FRNet` + 12 `frag_*` + `Adduct-SMARTS` 物理 + 三家族 Fréchet 融合 + Top-100 救援 + 双验证 Analog + `metric_key` 去重回填）；
   - 两支候选全部通过 `Cohort B` & `Cohort-NP1500` 零劣化审计、Spectral-Permutation 审计、`< 1 MB` 检查、`submission_guard.py PASS`，打包为私有数据集 `intoxicatinglips/casmi26-strong-candidates-v3`，推上 Kaggle T4 运行，逐一核验 `000-candidate-receipt.json == "applied"` 后完成提交。

---

## 3. 执行与提交日志（实时回填）

- `[2026-12-04 01:54+08]` 对照组 `control-public-0521` 已完成提交（Submission Ref `59313169`，Public LB 待出分）。
- `[2026-12-04 03:24+08]` **`S1-v2`（Pure-MS2）**：Kaggle T4 `COMPLETE`，回执验真 `status="applied", rows=400, elapsed_s=13.58s`（[s1-v2-receipt.json](file:///root/autodl-tmp/enveda-casmi-2026/remote_outputs/s1-v2-receipt.json)），已成功提交（**Submission Ref `59315657`**）。
- `[2026-12-04 03:25+08]` **`S2-v2`（DreaMS-v2 + Gated Bio-Prior + 3-Family Fréchet）**：Kaggle T4 `COMPLETE`，回执验真 `status="applied", rows=400, elapsed_s=40.73s`（[s2-v2-receipt.json](file:///root/autodl-tmp/enveda-casmi-2026/remote_outputs/s2-v2-receipt.json)），已成功提交（**Submission Ref `59315667`**）。今日剩余 2 发额度保留给 Wave-3 `S3-v3` 与 `S4-v3`。
- `[2026-12-04 03:17+08]` **Wave 3.1 完成**：构建 `Cohort-NP1500`（1,500 MSG-disjoint & Cohort-B-disjoint 真实天然产物，750 双模式，29,735 候选），完成 `src/adduct_physics.py`、`src/metric_key_dedup.py`、`src/upstream_recall_rescue.py` 并全部通过 `unittest`。
- `[2026-12-04 03:18+08]` **Wave 3.2 突破（Fail-Fast 一次修正成功）**：`DreaMS-MSAlign v3`（Multi-Spectrum Set-Attention + 22 加合物含 35 万二聚体 + Spectrum-Subset Dropout + 校准 Soft-Tanimoto FP）单折 Fold 0 即在 Cohort B DISJ 达到 **`cos_AUC=0.8931 / MRR=0.6163 / FP_AUC=0.7160`**（全面碾压 v2 5 折集成 `0.8663 / 0.6081 / 0.6590`）；在 `Cohort-NP1500` Fold 0 达到 **`AUC=0.9129 / MRR=0.7520`**，与 v2 融合跃升至 **`MRR=0.7724 / Top-1=66.33%`**（`+0.0445 MRR / +6.0% Top-1`）。Fold 1 已达单折 `AUC=0.9037 / val_ISO=0.9476`，Folds 2–4 正在 RTX 4080 训练中。
- `[2026-12-04 03:58+08]` **Wave 3.2 5 折完整收敛**：5 折 `DreaMS-MSAlign v3` 最终零样本 Cohort B DISJ 达到 **`cos_AUC = 0.91239` / `fp_AUC = 0.71505` / `cos_MRR = 0.66957` / `Top-1 = 51.40%`**（较 v2 5 折 `0.8663 / 0.6590 / 0.6081 / 44.9%` 全面碾压 `+0.0461 AUC / +0.0615 MRR / +6.5% Top-1`，较公开 `neural_score` 暴涨 `+0.1623 AUC / +0.2130 MRR / +25.6% Top-1`）；`Cohort-NP1500` 严格 5 折 OOF 达 **`AUC = 0.90720 / MRR = 0.76056 / Top-1 = 65.33%`**。
- `[2026-12-04 04:15+08]` **Wave 3.3 双层精排训练与全套防退化审计通过**（[report.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/wave3-final/report.json)）：
  - **Level-1 `NP1500` 纯 MS2+物理核心**（1,500 真实天然产物，零 `baseline_rank`/零生物先验）：`NP1500` OOF **`AUC = 0.9630 / MRR = 0.87255 / Top-1 = 80.93%`**；**`Cohort B` 100% 跨领域零样本达 `AUC_disj = 0.9684 / MRR_disj = 0.77138 / Top-1 = 65.42%`**。
  - **`S3-v3`（Super-0521 N1 超集 + 5 折 DreaMS v3+v2 + NP1500 Core + Adduct-SMARTS + 门控生物先验 + Top-100 召回救援 + `metric_key` 去重回填）**：Cohort B ALL **`0.93594 (+0.01964)`**、DISJ **`0.93906 (+0.01402)`**、**`+5 / -0`**（零劣化！）、`R1_drops = 0`、`Sp(6-25) = 0.9911`、`MS2_attrib = +0.0383`；notebook 体积 `888.3 KB`。
  - **`S4-v3`（100% 零生物先验 Pure-MS2 多模态堡垒 + N1 超集 + 5 折 DreaMS v3+v2 + NP1500 Core + Adduct-SMARTS + Top-100 召回救援 + `metric_key` 去重回填）**：Cohort B ALL **`0.93733 (+0.02103)`**、DISJ **`0.93906 (+0.01402)`**、**`+5 / -0`**（零劣化！）、`R1_drops = 0`、`Sp(6-25) = 0.9901`、`MS2_attrib = +0.0393`；notebook 体积 `883.6 KB`。
  - 私有数据集 `intoxicatinglips/casmi26-strong-candidates-v3`（v2，76 文件 / 541.17 MB，76/76 SHA256 校验通过）与 14/14 端到端测试（含真实 Cell 37 冒烟验证）全部 `PASS`。
- `[2026-12-04 06:07+08]` **`S3-v3`（`intoxicatinglips/casmi26-s3-v3-super0521-dreams` v2）**：Kaggle T4 `COMPLETE`（~46.5 min），回执验真 `status="applied", rows=400, dreams_v3_folds=5, dreams_v2_folds=5, live_ice_mols=12, live_gl_mols=12, backfilled=76, elapsed_s=34.94s`（[s3-v3-receipt.json](file:///root/autodl-tmp/enveda-casmi-2026/remote_outputs/s3-v3-receipt.json)），已成功提交（**Submission Ref `59319574`**）。
- `[2026-12-04 06:09+08]` **`S4-v3`（`intoxicatinglips/casmi26-s4-v3-pure-ms2-fortress` v3）**：Kaggle T4 `COMPLETE`（~48.4 min），回执验真 `status="applied", rows=400, include_gated_bio=false, dreams_v3_folds=5, dreams_v2_folds=5, live_ice_mols=12, live_gl_mols=12, backfilled=76, elapsed_s=50.39s`（[s4-v3-receipt.json](file:///root/autodl-tmp/enveda-casmi-2026/remote_outputs/s4-v3-receipt.json)），已成功提交（**Submission Ref `59319617`**）。今日 5/5 提交额度全部安全落袋（`0 submissions remaining today`），全部 5 发正在 Kaggle 隐测试集评分队列（`PENDING`）。
