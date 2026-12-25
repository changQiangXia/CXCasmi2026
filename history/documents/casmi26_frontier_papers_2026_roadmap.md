# Enveda CASMI 2026 — 2025–2026 前沿论文深度研讨与 Day 2–9 冲 Top-10 路线图

> **生成时间**: `2026-12-05 03:41+08`
> **协作**: Antigravity（实时检索截至 2026 年底质谱前沿论文 + 工程可行性评估）× Codex `v0.153.4`（深度批判、ROI 排序与防泄漏协议审计）
> **目标**: 在今日 Wave-6 锁定 Gold 地板（`0.535+`）后，用剩余 9 天（Dec 6–14）系统冲击 **Top-10（`0.543+`）** 与 **Top-3 拉伸目标（`0.555+`）**。

---

## 一、2025–2026 质谱分子鉴定核心前沿文献地图

1. **`GLACIER`（Coley Group, Mid-2026 — MassSpecGym 当前 #1 SOTA: Mass Top-1 `70.0%` / Formula `49.9%`，比 ICEBERG 快 8×）**：将质谱碎片预测建模为分子图上的 **DETR 式目标检测**（学习 fragment query 直接对齐原子子图，单阶段输出碎片子图与强度，再加对比微调做检索）。公开权重仅支持正离子 `[M+H]+`，缺 timsTOF 与负离子。
2. **`MARASON`（Early 2025 — 检索增强神经图匹配 RAG）**：先从干净参考谱库检索 Top-K 相似谱邻居 $(s_k, G_k, \text{sim}_k, \Delta m_k)$，再对候选图 $G_c$ 与邻居图 $G_k$ 做**显式节点/边亲和度与精确质量转移匹配**。
3. **`FraGNNet`（TMLR 2025）与 `FIORA`（2025）**：基于化学键局部邻域的物理键断裂 GNN，预测高分辨精确碎片概率分布（摒弃粗粒度 `1-Da` 稠密直方图），并联合预测 RT/CCS。
4. **`MADGEN`（ICLR 2025）与 `DiffMS`（ICML 2025）**：`MADGEN` 采用「骨架检索 → 谱条件衍生」两阶段破局 de novo；`DiffMS` 采用已知分子式约束的离散图扩散模型。
5. **2026 Conformal / 不确定度感知检索、测试时自适应（ICLR 2025/2026）与亚式母子峰分析（MDR）**：利用多模型分歧/熵/margin 在域偏移下动态路由，并利用高分辨母子峰质量差校验亚式合理性。

---

## 二、Antigravity × Codex 前沿方向 ROI 终极排序

| 排名 | 前沿方向 | 相对当前预计净 `ΔMRR` | 周期 / 风险 | 裁决结论 |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **`MARASON-lite`（谱库邻居图匹配 RAG + 精确 `Δm` 峰转移支持）** | **`+0.003 ~ +0.009`** | 4–5 天 / 中风险 | **#1 核心主线！唯一真正引入全新外部证据的范式** |
| **2** | **Uncertainty / Agreement / Margin 自适应 Gating（Conformal 思想去硬截断）** | **`+0.001 ~ +0.003`** | 1–2 天 / 低风险 | **必做！保护并放大 RAG + 双神经收益，防 OOD 震荡** |
| **3** | **`FIORA/FraGNNet-lite` 无标签高分辨物理残差特征（含 MDR 母子峰）** | **`+0.001 ~ +0.003`** | 2–3 天 / 中风险 | **只做无标签物理特征，绝不从零硬训键断裂 GNN** |
| **4** | `GLACIER-lite`（子图难负样本对比学习） | `0 ~ +0.003` | 4–6 天 / 高风险 | 仅在 RAG 完成后若有富余时间做 24h spike |
| **5** | `MADGEN` 骨架生物转化提案 | `0 ~ +0.004`（方差大） | 4–6 天 / 高风险 | **仅作为 RAG / ACR 的 Class-3 候选提案子模块，不独立立项** |
| **❌** | 完整 `DiffMS` 扩散生成器 / 公开 `GLACIER` 直接迁移 / 硬 Conformal 拒识 | 负收益 / 超时 | 极高风险 | **直接否决！**（详见第四节避坑清单） |

---

## 三、三大高 ROI 方向最小可行架构（MVP）

### 3.1 排名 #1：`MARASON-lite`（谱库邻居图匹配 RAG）
- **为什么 100% 正交于 `FLARE-v2 + DreaMS-v6`？**
  - 当前所有神经模型均孤立评估 `(query_spectrum, candidate_graph)`，**完全没用到我们 `2.54M` 干净非 NIST 真实谱库（`282,951` 分子）中的谱库近邻结构证据**！
  - 在 **Class-2（PubChem 有、训练集无）** 和 **Class-3（全新天然产物）** 上，真实结构几乎总与库中近邻共享**守恒核心骨架 + 精确生物转化质量差 $\Delta m$（`+O, +CH2, +Hexose, +Acetyl`）+ 偏移碎片峰**。
- **核心打分公式**：
  $$S_{\text{RAG}}(c \mid q) = \sum_{k=1}^{K} w_k(q) \Big[ \text{GraphSim}(G_c, G_k) + \text{ShiftedPeakSupport}\big(q, s_k, \Delta m(G_c, G_k)\big) + \text{CoreScaffold}(G_c, G_k) \Big]$$
- **最小可行工程落地（不训练巨型图匹配 GNN，T4 极速可跑！）**：
  1. **三路近邻召回**：复用 `DreaMS` embedding + 低分辨 bin cosine + 中性丢失指纹，取并集后按分子去重（MMR，防止多谱分子霸榜），保留 `Top 20–50` 个异分子近邻；
  2. **三合一强证据特征**：
     - 结构相似度：Morgan/MACCS Tanimoto、MCS 原子/键重合、Murcko 骨架一致、候选-近邻分子式差 $\Delta F$ 是否属于合法生物转化；
     - **高分辨偏移峰支持（杀手特征）**：检查 query $q$ 与近邻谱 $s_k$ 中满足 `q_peak - s_peak ≈ M(G_c) - M(G_k)`（`±5–10 ppm`）的支持峰强度和占比！
  3. **轻量排序器**：只在 shortlist 上用 LightGBM/LambdaRank 或 2 层 MLP 排序，按 query 内 rank percentile 与 `FLARE-v2 / DreaMS-v6` 融合。
- **分群预期增益**：Class-1 `+0.000~0.003`（防掉名次）；**Class-2 `+0.005~0.018`**；**Class-3 `+0.005~0.025`**（近邻存在时）；总体中枢 **`+0.004 ~ +0.007`**，高覆盖可摸 `+0.009`。

### 3.2 排名 #2：Uncertainty / Agreement / Margin 自适应 Gating
- 从 Conformal 论文中吸收**不确定度建模与保守路由**，**坚决不用硬阈值拒识**（MRR 指标下硬排除极度危险！）。
- 利用 OOF 提取每分子的 `FLARE/DreaMS/RAG` Top-K 一致度、Top-1 margin、分数熵、最大近邻相似度、polarity/instrument/峰数 OOD 标记，输出平滑收缩门控权重：
  $$S_{\text{final}} = S_{\text{base+omni}} + \lambda(q) S_{\text{RAG}} + \mu(q) S_{\text{physics}}$$
  - 多模型一致且近邻支持强时增大 $\lambda(q)$；冲突或 OOD 时自动收缩到 0，无缝回退 `FLARE-v2`！

### 3.3 排名 #3：`FIORA/FraGNNet-lite` 无标签高分辨物理残差特征
- 严禁把观察峰反推键断裂当监督标签（循环自证陷阱！）。
- 只提**纯无标签、仅依赖候选自身分子式（严禁使用 query 真值分子式！）**的高分辨特征：母峰-子峰质量差（MDR）是否在 `5–10 ppm` 内匹配候选分子式的合法亚式丢失、合法键切割解释率、亚式歧义度惩罚与独立通道数。若加入后与 `FLARE-v2` 相关度 `>0.95` 直接砍掉！

---

## 四、2.54M 谱库 RAG 严格防泄漏协议与避坑红线

### 4.1 9 条防泄漏铁律（缺一不可）
1. **Molecule-level split**：按 canonical connectivity / InChIKey-14 切分，严禁按谱图随机切；
2. **Source/Instrument-disjoint** + **Strict Murcko Scaffold-OOD** 双报告（后者专门模拟 Class-3）；
3. 验证 query 的近邻索引**严禁包含验证集自身**，且强制排除同分子、立体异构体、同位素体与近似重复谱；
4. 同时报告 `exact-match allowed` 与 `exact-match prohibited` 两组指标；
5. **严禁把 query ground-truth formula 当输入或硬约束**（训练有、推理无，MassSpecGym-in-the-Wild 2026 头号泄漏坑！）；只允许用 candidate 自身分子式；
6. 近邻 Top-K 强制按分子去重（MMR）；
7. 排序器绝不输入分子名、库流行度、source ID；负样本必须用同分子式/同骨架/近母离子的难负样本；
8. Gating 参数严格嵌套 OOF 校准。

### 4.2 会输掉 9 天的高风险陷阱（明确否决）
- ❌ **Formula-Constrained `DiffMS`**：隐藏测试集无真分子式，一旦式错即团灭且 T4 严重超时；
- ❌ **完整从零复现 `GLACIER` DETR 或盲信公开正离子权重**：缺子图碎片监督，正离子域偏移严重；
- ❌ **硬 Conformal 拒识**：与 MRR@25 排名指标错配；
- ❌ **45 个 slot 反复暴力搜融合权重**：极易过拟合公榜、私榜洗牌！

---

## 五、今日微启发与 Dec 6–14 冲榜时间表

- **今日 `S10/S11` 零训练微启发**：在 `S10` 融合中落实 **Per-fold Rank Matching + Agreement/Margin 自适应融合审计**（先在严格 OOF 上验证是否优于线性静态权重；不过门不强塞！）。
- **Dec 6（Day 2）**：搭建严格 `molecule-disjoint + scaffold-OOD` RAG 索引，先测 **RAG Oracle Upper Bound**（仅当 `oracle >= +0.008` 才全力投入，否则及时止损！）。
- **Dec 7–9（Days 3–5）**：落地 **`MARASON-lite` 谱库邻居图 RAG + 精确 `Δm` 峰转移支持 + `MADGEN/ACR` Class-3 有限生物转化提案**。
- **Dec 10（Day 6）**：加入无标签 `FIORA/FraGNNet-lite` + MDR 物理残差特征并做相关性去冗。
- **Dec 11（Day 7）**：嵌套 OOF 训练 **Uncertainty/Agreement 自适应 Gating** 并做全量消融。
- **Dec 12–14（Days 8–10）**：冻结主模型、完成全链路校准与回滚封版，以最稳的 2 发（1 发 Pure-MS2 Fortress + 1 发 RAG+Gating 旗舰集成）锁定私榜高分！
