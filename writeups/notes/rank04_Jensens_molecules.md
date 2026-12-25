# #4 Solution Note: Jensen's mole(cule)s — `0.465 Private` (未选保守融合达 `0.476`)

- **Final Rank**: **#4 (Gold, of 7,425 teams)** | **Private LB**: **`0.465`** (`Public 0.526`)；未选保守融合版 `v21-1` 达 **`0.476 Private`** (`Public 0.524`)！
- **Writeup Title**: *4th Place Solution: Gated Multi-Modal Ranking & Bidirectional Reranking*
- **Original Link**: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/casmi-2026-4th-place-solution
- **Open-Source Repo (MIT)**: https://github.com/keithtyser/enveda-casmi-2026
- **Raw Copy**: [`../raw/rank04_casmi-2026-4th-place-solution.md`](../raw/rank04_casmi-2026-4th-place-solution.md)

## 核心架构：门控多模态排序 + 双向 Transformer 精排 + 方差保持重标定

1. **三类等权验证面板（4,499 分子）**：
   - 5-fold 按 `256,710` 唯一结构严格分组；在 4,499 开发集上 Class 2 占 84.4%，因此模型选型前先强制赋 **Class 1 (`1/6` Enveda timsTOF + `1/6` GNPS) / Class 2 (`1/3`) / Class 3 (`1/3`)** 固定三类等权。
   - **合规与隔离**：严格剔除 NIST20/23、METLIN、AnalytiCon/MEGx、AGPL (BMDMS-NP) 与历史 CASMI 基准；Coordinator 独立掌管答案表防止泄漏。
2. **Stage 1（7 大模型家族 × 5 折 = 35 模型 + 三路门控排序器 → `0.512 Pub / 0.472 Priv`）**：
   - 检索库：PubChem + LOTUS + COCONUT + LIPID MAPS + ChEBI + PubChemLite + NPAtlas；训练库余弦 `≥0.95` 且 `margin ≥0.03` 设为保护查询（不动）。
   - De novo 生成：宽束宽 `128`（另 2 解码器各 `64`），结合 FIORA-v2 筛选至多 `8` 个非重复新结构。
   - 7 大家族：`FormulaCF`、`MIST`、`FRNet`、Fragment Cross-Encoder、高分谱预测器、GINE 谱预测器、`SpecGPT`。
   - **门控排序器**：`106` 特征（36 LightGBM + 12 XGBoost + 4 ListNet，含单调约束），用 `s(c) = g·p_D(c) + (1-g)·p_G(c)` 将数据库头 `p_D` 与生成头 `p_G` 解耦（避免高噪生成候选稀释强数据库概率）。
3. **Stage 2（4 个双向 Transformer + 20 组 5-fold LoRA INT8 合并精排）**：
   - 同时做 **P2S（峰 → 分子式+SMILES，原仪器+QTOF 双标签平均）** 与 **S2P（结构+条件 → 峰）** 双向打分，且对单一生成家族自产候选做**自提案掩码（self-proposal masking）**防自恋打分！
   - 3 轮适配器微调：先用 5-fold FIORA-v2 在 25 万分子上生成 **150 万合成谱**混训，再在真实同式异构体（16→24 候选）上用双向排序+Margin(`1.5`)+KL(`0.15`) 损失精调。
   - **方差保持重标定（Variance-Preserving Reranking）**：在 log 概率空间叠加 `w·clip(sd(x),1,4)·z` 后严格还原原均值与原标准差再 softmax，避免破坏 Stage 1 校准尺度。
4. **极具价值的化学信息学工程细节**：
   - **RDKit 规范键顺序铁律**：必须**先去立体化学，再规范互变异构体**，再取 InChIKey 前 14 位！在 30 万结构上实测顺序颠倒会改变 **0.52% 的天然产物键**。

## 关键教训
- **模拟新颖性陷阱（Simulated Novelty Trap）**：仅在生成成功的 610 个分子上剥离 DB 分数评测，把 `Shift 30` 评到虚高的 `0.670`，结果线上 Private 暴跌至 `0.397`（vs 保守版 `0.476`）。
- **公榜 0.002 噪声的代价**：仅因 Public 高 `+0.002`（`0.526 vs 0.524`）放弃保守融合版，白白损失 `-0.011` Private（`0.465 vs 0.476`，痛失 #3！）。
