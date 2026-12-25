# #3 Solution Note: Camaro — `0.473 Private` (未选 `100% 80ch` 达 `0.479`)

- **Final Rank**: **#3 (Gold)** | **Private LB**: **`0.473`** (`Public 0.559`)；其全量 80ch 版本达 **`0.479 Private`**（`Public 0.549`）！
- **Writeup Title**: *3rd place solution*
- **Original Link**: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/3rd-place-solution
- **Raw Copy**: [`../raw/rank03_3rd-place-solution.md`](../raw/rank03_3rd-place-solution.md)

## 核心亮点：教科书级的无泄漏验证 + 80ch 候选对相似度注意力

1. **三层无泄漏验证与纪律**：
   - **严格 2D 结构隔离**：全上游模型按 14 位 InChIKey + 去立体互变异构体隔离，并剔除泄露仪器信息的特征（峰数、谱数、仪器标志）。
   - **三类复合 CV**：~1,960 个外部留出分子 + 通过删谱/删库模拟的 timsTOF Class 2 / Class 3 测试 + Class 1 护栏。
   - **预注册门禁 + 泄漏审计**：100-fold 嵌套骨架 CV + 分子内特征打乱对照；后期审计发现 **80 个分子存在隐蔽同位素泄漏**，清理后某预训练指纹模型的"增益"瞬间归零并果断砍掉。
   - **原则拒绝"知名度"捷径**：加 PubChem 文献/专利数能让本地 CV 暴涨 `+0.035`，但作者凭第一性原理直接拒绝；同样按原则拒绝了两个本地 `+0.005` 的后期覆盖（保留中性丢失惩罚会让 Private 暴跌 `-0.010` 至 #6）。
2. **公私榜完全反向的铁证（80ch 成对注意力权重实验）**：
   - 将候选对边特征从 32ch（Morgan）升级到 **80ch（Morgan + AtomPair + TopologicalTorsion 多带宽 RBF 核 + RankNet Loss）**：
     - 80ch 权重 `0% → 30% → 50% → 100%`：
     - **Public LB 单调下降**：`0.560 → 0.559 → 0.555 → 0.549`
     - **Local CV 与 Private LB 同步单调暴涨**：`0.472 → 0.473 → 0.477 → 0.479`！
3. **五阶段流水线（2×T4 `< 7h`）**：
   - **Stage 1（物理校准 + ~870 候选/分子）**：正离子 timsTOF 加 **`+1e` (`+0.00054858 Da`) 电子质量校正（`+0.003–0.004` LB）**；XGBoost 分子式预测（Top-1 `95.2%` + OOD 兜底）；候选来自 Reference+COCONUT (`712k`) + **PubChem 106M 级联多信号检索 (`+0.007` LB)** + 碎片切割重组 Class 3 生成器。
   - **Stage 2（六大零泄漏正交打分器）**：库/类似物匹配 + ICEBERG + GLACIER + **9 模型 GrAFF-MS** + **检索增强 MS2 预测器（MARASON 启发，条件于 Top-3 最近参考谱！）** + 碎片-峰交叉注意力匹配器。
   - **Stage 3（三分支集合排序，135 模型共享 80ch 相似度表）**：Base Set Ranker (35%) + 类似物/一步编辑分支 (15%) + 成对相似度注意力分支 (50%) + Class 1 路由护栏。
   - **Stage 4（冻结原分 Class 3 +20 候选 & Top-25 精排）**：严格冻结原候选分数（`max|d|=0.0`），仅对 20 个碎片重组新候选打分（`+0.0022` CV，`0.000` LB 退步），再由 **9 个 256-peak 高分辨率碎片-峰交叉注意力模型（含硬负例异构体对决）** + MARASON 精排 Top-25。
   - **Stage 5（工程 QA）**：InChIKey-14 去重、重下载 MD5 校验、坏 SMILES 压测、CPU 数值一致 (`< 1e-15`)、2×T4 全干跑。

## 被门禁拒绝的关键方向
- 12 个公开共享的预训练神经打分器（在 307 个严格未见分子上仅 `-0.0013` 到 `+0.0006`，判定过拟合 MassBank/GNPS 重叠）；
- 4 个额外指纹预测模型（清理 80 个同位素泄漏分子后归零）；
- 4.83M 异构体差值峰训练与假参考分类器（近随机 `0.38–0.57`）；
- 超过 20 个 Class 3 重组新候选（多余假阳性抵消召回）。
