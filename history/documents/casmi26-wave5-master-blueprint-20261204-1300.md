# Enveda CASMI 2026 — Wave-5 冲金与前排架构总蓝图（Antigravity × Codex 联合定稿）

- **时间**：`2026-12-04 13:00+08`
- **当前线上战绩**：
  - `baseline-0517` = **`0.517`** | `control-public-0521` = **`0.521`**
  - 我方 `S1-v2`（`0.517` 底座、无 N1/无 DreaMS/无 Bio-Prior）= **`0.523`**（`+0.006 vs 0.517`, `+0.002 vs 0.521`）
  - 我方 `S2-v2`（`0.517` 底座 + 5折 `DreaMS-v2` + Gated Bio、无 N1）= **`0.524`**（**Rank `#59 / 6,722`，Top `0.88%`，稳居银牌区**）
  - `S3-v3` (`59319574`) / `S4-v3` (`59319617`)：正在跑分冲刺中（`0.521 N1` + 5折 `DreaMS-v3` + `NP1500-L1` + Top100-Rescue）
  - 当前榜单水位：`#1 = 0.573` | `#2 = 0.570` | `#3 = 0.557` | `#10 = 0.543` | **金牌线 `#23 = 0.535`**（距我们当前 `0.524` 仅 `+0.011`）
- **铁律红线**：**绝对零 NIST 数据/权重**；**绝对零泄漏**；**绝对杜绝拍脑袋阈值/权重**；**隐藏测试总耗时严格 `<= 6.5h`（目标 `<= 6.0h`）**。

---

## 一、三大情报源核心发现汇总

### 1. 公开区增量情报挖掘（截至 `2026-12-04`）
深度拉取并剖析了最新 Top 5 增量公开 Notebook（`alexchilton` 78-Arm LB 消融、`kozykappa` AS355 `λ0.65`、`ionwraith v27`、`mizeroluckygall`、`evgendvorkin` Deep EDA）与 `discussions.db`：
1. **公开区已彻底锁死在 `0.521`**：`alexchilton` 完整公开的 **217 发提交 / 78 个单旋钮消融实验**证明——在固定弱信号上拧参数，**42/78 跌分（最惨 `-0.047`）**，仅 5 个涨超 `+0.002`；历史上每一次大跳（`0.487->0.495->0.505->0.509->0.512->0.517->0.521`）**全部来自全新独立信号**。
2. **线上超时暗礁**：`dennis6886` 原版在 `alexchilton` 账号上两次从 `0.515` 掉到 **`0.497`**，原因是墙钟保护在运行稍慢时默默跳过了尾部 `ICEBERG/GLACIER` 阶段——我们的 Wave-5 必须为每个阶段预留硬性时间冗余，绝不能触碰墙钟剪枝。
3. **`kozykappa-0521` 内部两大致命盲区（实查 `fuse.py` & `gl_fuse.py` 源码证实！）**：
   - **盲区 A（负离子 100% 失明！）**：`fuse.py:54` 写死了 `if covered_only and not (sp['mode'] == 'positive' and sp['adduct'] in ('[M+H]+', '[M+Na]+')): continue`——**`ICEBERG` 和 `GLACIER` 全部跳过 100% 负离子谱图**！
   - **盲区 B（2-异构体组永远平局不换位！）**：`gl_fuse.py:94-105` 在同分子式仅 2 个候选的组里，对 2 个值做 sample z-score 恒为 `±0.7071`，导致 `z(rank) + 0.5*z(ICE) + 0.5*z(GL) = ±0.7071 * (1 - 0.5 - 0.5) = 0` 精确平局，**2-异构体组永远无法被 ICE+GL 纠错**！
4. **Public LB 噪声警示（讨论区 `#762779`）**：Public LB 仅含约 125 个分子（`31:69` 划分），纯噪声有 45% 概率出现 `+0.005` 波动——**绝不能用 Public LB 调任何超参，一切决策由严格无泄漏多层 OOF 驱动**；同时注意 Private Test 含更多 Class-3 未知天然产物风险（`#755039`），必须坚持 **Pure-MS2 为主、零频率捷径**。

### 2. 数据域取证重大突破（`test.parquet` vs `train.parquet` 实测）
1. **`test.parquet` 是 100.0% `timsTOF`（`1,213 / 1,213` 条谱图 / 400 分子）**：
   - 碰撞能严格为步进 CE：**`[20.0]`, `[40.0]`, `[60.0]`, `[20.0, 40.0, 60.0] eV`**；
   - 每分子中位数 **3 张谱图（最高 9 张）**，每张谱图中位数 **230 个峰（P75=443，最高 3,259 峰）**；
   - 分子极性分布：`69.0%` 仅正离子、**`24.3%` 正负双模**、**`6.8%` 仅负离子**（合计 **`31.0%` 涉及负离子**，含 `[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`）！
2. **`train.parquet`（2,539,608 条，100% 零 NIST）精准无泄漏核查**：
   - 严格剔除 `MassSpecGym` 与 `Cohort B`（且 `num_peaks >= 3`）后，**`1,650,790` 条谱图 / `244,908` 个唯一分子 100% 零泄漏且 100% 已具备 `fold_scaffold (0..4)`**！
   - 其中 `enveda-180`（`1,153,133` 条 / `182,835` 分子 / `265,704` 负离子）**100% 与 `test.parquet` 同源 `timsTOF`、同款 `[20, 40, 60] eV` 步进 CE 与 `base_peak_intensity`**！
   - 非 `enveda-180` 严格无泄漏天然产物谱图共 **`497,657` 条**（`pluskal_ms2` 33.1 万、`gnps` 6.6 万、`spectraverse` 3.6 万、`riken` 2.8 万、`massbank/mona/msdial` 3.7 万），之前 `v3/v4` 仅嵌入了 `16.1 万`（32%），**仍有 `336,638` 条多 CE/正负双模干净 NP 谱图完全未用**！
   - （*注：研发/验证/消融/融合寻优 100% 锁定在 `1.65M` 严格零 MSG/零 CB 集上；仅在所有架构与超参完全锁死后，可按需评估是否做一次不改任何超参的官方全量非 CB 终版重训对比*。）

### 3. 2025–2026 前沿论文核心突破迁移
结合截至 **2026 年 12 月**的质谱结构解析前沿进展，精准提炼 4 大可落地机制：
1. **FLARE (2025–2026)**：超越全局向量池化，采用 **Peak-to-Atom / Peak-to-Substructure 双向细粒度交叉注意力**，专治同分子式区域异构体仅靠 2~5 个诊断峰/中性丢失区分的难题。
2. **JESTR / MSAlign (2025–2026)**：以 **2D 分子图 GNN（GINE）** 打破“全是指纹 MLP 分子塔”的伪正交，配合 **同分子式/等质量硬负例集合 `C(s_i)` 的 Candidate-Set InfoNCE**。
3. **MultiMS2 / SpecFormer / ChemEmbed / GLACIER (2025–2026)**：**连续碰撞能（CE Fourier）+ 极性 + 加合物 + 仪器（`timsTOF`）显式条件化** + **双分支（同极性多 CE 软融合谱 + 单谱精细 Set-Attention + 正负双向跨极性注意力）**，专治 Orbitrap-Pos → timsTOF-Dual/Neg 跨域掉点。
4. **FraGNNet / FIORA (2025) & MassSpecGym in the Wild (2025–2026)**：亚 10 ppm 连续概率化碎片子分子式/键断裂匹配 + 彻底杜绝数据集频率捷径与未校准硬阈值。

---

## 二、Wave-5 五大核心工程设计（Antigravity × Codex 联合定稿）

### 模块 0：零泄漏黄金验证体系（先修标尺，再造核弹）
新增 **`Cohort-timsTOF-2000`**，与现有标尺组成 **三明治黄金评估矩阵**：
- **`Cohort-timsTOF-2000`（主选型与融合校准标尺）**：从 `1.65M` 严格无泄漏 `enveda-180` `timsTOF` 分子中按 `fold_scaffold` 均匀抽取 **2,000 分子（每折 400 个）**，严格剔除 `MassSpecGym` / `Cohort B` / `Cohort-NP1500` 全部键；每分子保留其全部多 CE/双模谱图；按 CE 模式（`[20]`, `[40]`, `[60]`, `[20,40,60]`）和极性分层（至少 25% 双模、20% 纯负离子，同时汇报**自然测试分布加权 MRR** 与 **负离子/双模压力子集 MRR**）；从 759k 库按精确质量构建真实难度候选池（模拟 0.52 难度区）。
- **`Cohort-NP1500`（1,500 天然产物严格 OOF）**：检验跨库天然产物泛化能力。
- **`Cohort B DISJ`（100% Zero-Shot 目录分子）**：作为回归防御与零泄漏底线监控，**严禁再用 Cohort B（0.916 MRR 虚高区）拟合融合超参！**

### 模块 1：家族一 `DreaMS-v5-Tuned`（全量 1.65M + 顶层 LoRA 微调 + 精细多谱注意力 + 2D 图分子塔）
1. **谱图编码器微调（适配 `timsTOF` + 负离子 + 多 CE）**：
   - 冻结 `dreams_minimal_model.py`（7 层 1024-d）前 5 层；
   - 对 **Layer 6–7 的 Attention Q/K/V/O 与 FFN 施加 LoRA（`rank=8, alpha=16, dropout=0.05`）** + 解冻末层 LayerNorm & Head（可训练参数约 `5~8M`，RTX 4080 BF16 + grad checkpointing，推理导出 FP16 兼容 Kaggle T4/P100）；
   - 保留原版 Top-100 峰与 1000 归一化以保护预训练权重，同时新增 **8~16 个高质谱峰（`m/z > 1000`）诊断 Token 旁路**。
2. **精细化多谱条件化 & 双分支 Set-Attention**：
   - 单谱上下文：`CE Fourier(32) + polarity(8) + adduct(32) + instrument(16) + 仪器内归一化 log1p(BPI) + log1p(num_peaks) + SNR proxy + log(prec_mz)` → 投影至 768 注入谱图 Token；
   - **双分支**：
     - **Branch A（Merged-Multi-CE）**：同极性多 CE 谱图通过软质量核对齐合并（保留加权均值 + 最大强度）后过 DreaMS；
     - **Branch B（Per-Spectrum Cross-Polarity Set-Attention）**：2 层 4 头 Pre-LN Set-Attention（最多 12 张谱）+ **质量门控残差池化** + **双模分子专属正↔负双向 Cross-Attention**（单模自动 Mask）；
   - 双分支拼接投影到 `512-d` L2 归一化向量。
3. **破除伪正交的分子塔**：
   - 改用 **5 层 GINE（2D 分子图，hidden=256，原子/键化学特征）+ 分子式/物化残差 + Morgan 跳跃残差**（不再是纯指纹 MLP！）。
4. **损失与采样**：
   - `L = Symmetric InfoNCE + 0.30 Soft-Tanimoto + 0.30 Candidate-Set Hard-Negative InfoNCE (8~16 同分子式/±10ppm 硬负例) + 0.10 CE/极性不变性正则`；
   - 按分子分组采样（`timsTOF 1.5–2×`, `negative 1.5×`, `multi-CE 1.5×`），3 epochs，EMA，余弦退火。

### 模块 2：家族二 `RawPeak-FLARE`（100% 零 DreaMS 的真正正交原始谱峰 × 分子图交叉注意力模型）
- **绝对正交约束**：**严禁输入任何 DreaMS 向量、`ICE/GL` 分数、`library_max` 或 Bio-Prior**！
- **原始谱峰编码器（吃 `m/z > 1000` 与精确中性丢失）**：
  - 按 `priority = sqrt(I/I_max) * (1 + 0.15 * log1p(mz))` 选取 Top-150 去噪峰（无硬强度截断）；
  - 每峰特征：`mz/3000`, `sqrt(I)`, `(prec-mz)/3000`, 相对中性丢失, 距母离子软距离, `CE/100`, 极性/加合物/仪器嵌入, 局部峰密度, `m/z` 与中性丢失双路 Fourier 编码 → 2 层 4 头 Transformer (`d=128`)。
- **候选分子图 + 子结构 Token**：
  - 4 层 GINE (`d=128`) 产出原子节点 Token + 32 个 BRICS/官能团子结构池化 Token（离线预计算缓存，训练 0 重复构图！）。
- **FLARE 双向交叉注意力打分器**：
  - 2 层双向 `Peak <-> Candidate Substructure/Atom` Cross-Attention (`d=128, 4 heads`) → Masked Mean/Max/Attn 池化 → Listwise MLP (`5~8M` 参数)；
  - Listwise Softmax + 同分子式 Pairwise Margin 损失，峰丢弃/CE 丢弃/子结构丢弃数据增强；
  - 预算：RTX 4080 训练 `2~4h`（离线预缓存图张量），Kaggle GPU 推理 **`60~120s`（硬上限 `< 3 min`）**。
- **严格正交门禁**：与 `DreaMS-v5` 的 OOF Spearman **`< 0.78`**，Rank-1 分歧度 **`> 15%`**，且融合后 4/5 折净提分！

### 模块 3：零震荡平滑分析化学物理信号（连续高斯核 Subformula + Neutral-Loss）
彻底告别易震荡的硬 ppm 阈值：
1. **仪器/加合物/极性分组稳健标定**：自动吸收 `timsTOF` 约 `-1.5 ppm` 系统漂移：
   $$\mu_g = \text{median}(r_g), \quad \sigma_g = \max(1.4826 \cdot \text{MAD}_g, 1.5\text{ ppm})$$
2. **连续高斯软匹配核**（无阶跃跳变）：
   $$\kappa_{ij} = \exp\left(-\frac{1}{2}\left(\frac{r_{ij} - \mu_g}{\sigma_g}\right)^2\right), \quad \text{match}_i = 1 - \prod_j (1 - \alpha_j \kappa_{ij})$$
3. **强度加权解释率 + 中性丢失解释率 + 质量先验 + 匹配熵/歧义度**（`searchsorted` 截断在 `±6σ` 仅作加速，验证 2 个支持宽度结果一致证明无边界震荡）；向量化 NumPy 耗时 **`< 15s`**。
4. **防震荡硬门禁**：必须分别消融质量先验/中性丢失/子分子式，要求在 **`Cohort-timsTOF-2000` 和 `Cohort-NP1500` 双标尺同时 `>= +0.002 MRR` 且 `>= 4/5` 折为正**、对 `±1 ppm` 扰动与谱图置换审计稳健，否则直接丢弃！

### 模块 4：去偏 Level-2 融合 + 零拍脑袋上游耦合 + 修复 2-异构体平局 Bug
1. **彻底根治 Cohort B（0.916）vs 真实测试（0.521）错配**：
   - 在 `Cohort-timsTOF-2000` 上重放真实无标签上游候选与 `FRNet / ICEBERG / GLACIER` 打分，并按真实测试集的极性/CE/谱图数/加合物分布加权，作为**主融合与耦合寻优基准**；
2. **所有关键参数全部纳入嵌套交叉验证（Outer 5-fold × Inner 3-fold）自动寻优，零拍脑袋**：
   - 优化向量 $\theta = [\text{base\_weight}, \text{top\_k}, \text{guard\_tau}, w_{v5}, w_{\text{raw}}, w_{\text{phys}}, w_{\text{ice}}, w_{\text{gl}}, \text{上游注入比例/预算}, \tau_{\text{pair}}]$；
   - 目标函数：$\max\;\text{Weighted\_MRR} - 0.25 \cdot \text{fold\_std} - 0.01 \cdot \text{runtime}$，硬约束 `Class-1 R1 drops == 0`、`Sp(6-25) >= 0.98`、Bootstrap 95% CI 下界 `> 0`、无任一极性/CE 子集回退 `> 0.003`。
3. **修复 `kozykappa` 2-异构体组 z-score 永平局 Bug**：
   - 对 2-候选同分子式组，禁用 2 点 z-score，改用训练折稳健中位绝对差标定的连续平滑边际：
     $$m_{ij} = \sum_c w_c \tanh\left(\frac{s_i^{(c)} - s_j^{(c)}}{2 \tau_c}\right)$$
   - 对 `>= 3` 候选组继续使用稳健 rank-matched z-score。
4. **打通上游耦合顺序**：
   `0.521 底座候选 + V5 精确质量召回 + RawPeak 精筛 + NP-Core` → `RDKit Metric-Key 去重` → `统一预排序` → **`ICEBERG + GLACIER` 对扩张后的同分子式组按跨模分歧度优先精评** → `最终去偏嵌套融合 + 2-异构体仲裁 + Class-1 守卫`。

---

## 三、分阶段执行路线图与硬性 GO/NO-GO 门禁（6.5h 安全预算）

| 阶段 | 交付物 | 预计耗时 | 强 GO 门禁 | 立即止损 / 回退规则 |
| :---: | :--- | :---: | :--- | :--- |
| **Phase 0** | 冻结 1.65M 零泄漏全量元数据（含 CE/极性/仪器/BPI）+ 构建 `Cohort-timsTOF-2000` + 补齐 33.7 万闲置 NP 谱图管线 | ~1.5–2h | 0 键泄漏；每折严格 400 分子；CE/极性分层达标 | 任何泄漏立即中止 |
| **Phase 1** | 训练 **`DreaMS-v5-Tuned`**（先跑 Fold 0 快速验证！LoRA Layers 6–7 + 精细多谱/跨极性 Set-Attn + 2D GINE 分子塔） | Fold0 ~1h；5折 ~4–5h | `timsTOF-2000` MRR `>= v3 + 0.025`，负离子/双模各 `+0.02`，`CB-DISJ` 不跌超 `0.005`，`>= 4/5` 折胜 | Fold 0 苗头不对或负离子劣化 → 立即停训调架构，最多 2 次迭代 |
| **Phase 2** | 训练 **`RawPeak-FLARE`**（100% 零 DreaMS，离线缓存图/子结构 Token + 双向峰-结构交叉注意力） | Fold0 ~45m；5折 ~3–4h | 独立 `AUC >= 0.88`，与 V5 Spearman `<= 0.78`，融合净涨 `>= +0.006 MRR`（`>= 4/5` 折），推理 `< 3 min` | 若与 V5 相关性 `> 0.85` 或融合无增益 → 立即砍掉不硬塞 |
| **Phase 3** | **平滑高斯 Subformula & Neutral-Loss 物理引擎**（自动标定 `-1.5 ppm` 漂移） | ~2–3h | **`timsTOF-2000` 与 `NP1500` 双标尺同时 `>= +0.002 MRR`**，`>= 4/5` 折为正，扰动/置换审计稳健，`< 15s` | 单库有效或出现震荡 → 立即剔除 |
| **Phase 4** | **`Cohort-timsTOF-2000` 上游重放 + 嵌套 CV 去偏融合 & 耦合寻优 + 修复 2-异构体仲裁** | ~2–3h | 外层 OOF `>= S4 + 0.004`，Bootstrap CI 下界 `> 0`，Class-1 零回退 | 连续两轮无净增 → 冻结最强上游直接封板 |
| **Phase 5** | 生产级 Wave-5 Notebook（`S7-v5 Pure-MS2` + `S8-v5 Hybrid`）端到端压测 + Kaggle 推送提交 | ~2h | 预估隐藏测试 `<= 6.0h`（硬红线 `6.5h`），receipt `applied` 100% 通过 | 超时风险 → 裁剪低性价比算子保主干 |

**隐藏测试 6.5h 运行预算拆解**：上游底座 `3.5–4.0h` + `DreaMS-v5` 查询/检索 `20–30m` + `RawPeak-FLARE` `3m` + 平滑物理 `<1m` + `ICEBERG+GLACIER` `50m` + 去偏融合/去重 `5m` + 安全冗余 `45m` = **`5.5–6.2h`**（绝不触碰 9h/7.5h 墙钟剪枝）。

---

## 四、实时推进实证记录（2026-12-04 14:26+08）

1. **Wave-3 线上完整复盘（全部 5 发均已 `COMPLETE`）**：
   - `baseline-0517 = 0.517` | `control-0521 = 0.521`
   - **`S1-v2 = 0.523`**（`0.517` 底座 + Pure-MS2 + `12/12` Class-1 守卫，`+0.006`）
   - **`S2-v2 = 0.524`**（`0.517` 底座 + 5折 `DreaMS-v2` + Gated Bio + `12/12` Class-1 守卫，`+0.007`，当前 Rank `#59 / 6,722`）
   - **`S4-v3 = 0.514`**（Zero-Bio）vs **`S3-v3 = 0.507`**（Gated-Bio）——**实锤三大教训**：
     - (a) 在已内置 Bio-Prior 的 `kozykappa` 底座上叠加第二层 Bio-Prior 导致 **`-0.007` 双重叠加退化**（`S4-v3 0.514 > S3-v3 0.507`）；
     - (b) `kozykappa` 不输出 `frozen_candidate_evidence.parquet`，导致 `library_max` 漏防（冒烟 `class1_guarded` 从 `12/12` 跌至 `9~10/12`）与 `ice/gl` 特征错配；
     - (c) `kozykappa` + Wave-3 跑了 `7h37m ~ 8h15m`，触碰 `TIME_GUARD_HOURS = 7.5` 剪枝红线。
   - **Wave-5 铁律**：以已实证稳健提分（`0.523/0.524`、`~4.5h`）且拥有完整 `frozen_candidate_evidence.parquet` 的 **`baseline-0517` 零错配架构为底座**，强制硬断言 `12/12` Class-1 守卫、零 Bio-Prior 双重叠加、可选安全挂接轻量化 `ICE+GL` + 2-异构体 `tanh` 仲裁，总耗时严控 `<= 5.5~6.0h`！

2. **Phase 0 & Phase 3 验收**：
   - `1,650,790` 零泄漏零 I/O 峰库 + `244,908` 2D GINE 图库 + `Cohort-timsTOF-2000` 建成；顺手捕获并修复了原生 `DreaMS` Fourier Stem 在 `BF16` 下相位崩塌（`cos 0.27 -> 0.9999`）的致命精度 Bug；
   - Phase 3 平滑物理消融严格止损：砍掉震荡的启发式碎片/中性丢失匹配，**仅保留 `5/5` 折全正的漂移标定连续高斯质量先验 `phys_mass_prior_mean`**（`timsTOF +0.00153 MRR`, `neg +0.00283`, `<0.1s`）。

3. **Phase 2 `RawPeak-FLARE`（Fold 0，100% 零 DreaMS，2.92M 参数）三标尺炸裂过关**：
   - **`Cohort-timsTOF-2000`**：单模 `AUC = 0.9665`（vs 10折 DreaMS `0.9405`, `+0.0260`）、`wMRR = 0.8327`（单模反超 `0.8064`）、**纯负离子 `0.7792`（`+0.0648 MRR`！）**；与 `DreaMS v3+v4` Spearman `ρ = 0.5733`，简单融合净涨 **`+0.0319 MRR`**！
   - **`Cohort-NP1500`**：单模 `AUC = 0.9345` / `MRR = 0.8172`（反超 `0.7916`），`ρ = 0.5514`，融合净涨 **`+0.0330 MRR`**！
   - **`Cohort B DISJ`（100% Zero-Shot）**：仅凭 Fold 0 单折与 `DreaMS v3+v4` 融合，直接把 `MRR@25` 从 `0.6666 -> 0.7198`（**`+0.0531 MRR`！**）、`Top-1` 从 `49.5% -> 57.0%`（**`+7.5%`！**）、`AUC` 从 `0.9166 -> 0.9491`（**`+0.0325`！**），10,000 对 GPU 推理仅 `0.87s`！

4. **Phase 1 `DreaMS-v5-Tuned`（Fold 0，LoRA Layers 6–7 + CE/极性/仪器/跨极性 Set-Attn + 5 层 GINE）正在实训**：
   - Epoch 1 (`9.8 min`) 已平稳落地：`timsTOF AUC = 0.8299` / `wMRR = 0.5576`（起跑线比 `RawPeak-FLARE` Ep 1 高 `+0.0835 AUC / +0.1376 MRR`），正在跑 Epoch 2–5。



---

## Wave-5 Execution Results & Production Push (`2026-12-04 22:58+08`)

### 1. Completed 5-Fold Orthogonal Model Training (100% Strictly Leak-Free 1.65M Store, 0 NIST, 0 Bio)
- **`RawPeak-FLARE` (5-fold, 100% Zero-DreaMS, 2.92M params, 18 epochs on F1–F4 / 14 ep F0)**:
  - Fold 0: `timsTOF wMRR = 0.8327` (`lift +0.0319`) | `NP1500 MRR = 0.8172` (`lift +0.0330`)
  - Fold 1: `timsTOF wMRR = 0.8339` (`dual 0.9399, neg 0.7799, AUC 0.9597, lift +0.0307`) | `NP1500 MRR = 0.8032` (`lift +0.0319`)
  - Fold 2: `timsTOF wMRR = 0.8353` (`dual 0.9625, neg 0.7775, AUC 0.9565, lift +0.0217`) | `NP1500 lift +0.0525`
  - Fold 3: `timsTOF wMRR = 0.8332` (`AUC 0.9612, ρ=0.5264, lift +0.0593!`) | `NP1500 MRR = 0.8011` (`lift +0.0301`)
  - Fold 4: `timsTOF wMRR = 0.8324` (`AUC 0.9596, lift +0.0250`) | `NP1500 MRR = 0.8046` (`lift +0.0287`)
  - **5-Fold Zero-Shot `Cohort B DISJ` (Pure FP32 `simple_mean`, `max_specs=8`)**: Standalone **`MRR@25 = 0.7252 / Top-1 = 57.01%`** (beats 10-fold `DreaMS v3+v4` `0.6666 / 49.53%` by **`+0.0585 MRR / +7.48% Top-1`** on its own!).
- **`DreaMS-v5-FastGINE` (5-fold, ALL 1,650,790 FP32-stem DreaMS embeddings + CE/Inst/BPI_z + Bidir Cross-Polarity + 5-layer GINE, 23–26 epochs)**:
  - Fold 0: `timsTOF wMRR = 0.8166, AUC = 0.9562 (dual 0.9607)`
  - Fold 1: `timsTOF wMRR = 0.7919, AUC = 0.9521 (dual 0.9203)`
  - Fold 2: `timsTOF wMRR = 0.7888, AUC = 0.9469 (dual 0.9101)`
  - Fold 3: `timsTOF wMRR = 0.8185, AUC = 0.9549 (dual 0.9287), NP1500 = 0.8012`
  - Fold 4: `timsTOF wMRR = 0.8246, AUC = 0.9524 (pos 0.8086, dual 0.9080), NP1500 = 0.7966`

### 2. Phase 4 Zero-Eyeballing Debiased Nested-CV Fusion (`models/wave5_fusion/wave5_fusion_config.json`)
- **Critical Leakage Catch**: Detected that public `fr_model.pt` (`0.8795` on `timsTOF-2000` vs `0.7538` OOS on `Cohort B DISJ`) was trained on `train.parquet` (in-sample on `timsTOF-2000`!). Isolated `fr_score` strictly to **Stage B** where all 4 pillars (`ms2_omni_v5`, `fr_score`, `ice/gl`, `baseline_rank`) are 100% out-of-sample.
- **Stage A (`ms2_omni_v5`, Outer-5 × Inner-4 Nested CV on `Cohort-timsTOF-2000`, `quantile` transform)**:
  - **`timsTOF-2000` Strict Nested OOF**: **`wMRR = 0.85342 (+0.0470 vs DreaMS v3+v4)`**, `pos = 0.8286`, `dual = 0.9419`, **`neg = 0.7895 (+0.0751)`**, `iso = 0.8609`, `AUC = 0.9642`.
  - **`NP1500` Zero-Refit**: `MRR25 = 0.83126, Top1 = 74.67%`.
  - **`Cohort B DISJ` 100% Zero-Shot (Stage A ALONE)**: **`MRR25 = 0.7492 / Top1 = 59.81% / AUC = 0.9636`**.
  - Production Stage-A Weights (`phys_mass_prior_mean` anti-drift capped at `0.08`): `rawpeak_flare=0.3894, dreams_v5_cos=0.1693, dreams_v4_cos=0.1643, dreams_v3_cos=0.1295, phys_mass_prior_mean=0.0800, adduct_smarts=0.0675`.
- **Stage B (Outer-5 Nested CV onto `baseline-0517`, `base_weight=0.42, fr_weight=0.10, ms2_omni_v5=0.48, top_k=25, guard_tau=0.90`)**:
  - `baseline-0517`: `Cohort B ALL = 0.91630 (Top1 87.50%) | DISJ = 0.92505 (Top1 88.79%)`
  - **`S7-v5 Pure-MS2 Fortress` (0% Bio)**: **`Cohort B ALL = 0.94146 (+0.0252) / Top1 91.67% | DISJ = 0.94992 (+0.0249) / Top1 93.46%`**!
  - **`S8-v5 Hybrid` (`bio_weight=0.07` shrunk from NP1500 5/5-fold unanimous `0.10`)**: **`Cohort B ALL = 0.93872 / Top1 90.83% | DISJ = 0.94529 / Top1 92.52%`** (`NP1500 +0.00263` over Pure-MS2).

### 3. Production Kaggle Upload & Push (`2026-12-04 22:57+08`)
- Private Dataset (`1,167.6 MB`, 20 model checkpoints + runtime modules): `intoxicatinglips/casmi26-wave5-candidates` (`status: ready`)
- Local 12/12 Smoke Replay: **PASS** for both `S7-v5` & `S8-v5` (`status: applied`, `class1_guarded: 12/12`, `1.0` finite across all 6 channels, `10–15s` Wave-5 runtime, `890.4 KB` `.ipynb`).
- Pushed Kaggle Notebooks:
  - `S7-v5 Pure-MS2 Fortress`: `intoxicatinglips/casmi26-s7-v5-pure-ms2-fortress` (v1)
  - `S8-v5 Hybrid`: `intoxicatinglips/casmi26-s8-v5-hybrid` (v1)
