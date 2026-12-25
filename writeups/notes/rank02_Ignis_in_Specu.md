# #2 Solution Note: Ignis in Specu (Johnny Lee / Beaachcities) — `0.486 Private`

- **Final Rank**: **#2 (Gold)** | **Private LB**: **`0.486`** (`Pick 1`), **`0.483`** (`Pick 2`, 纯 e2e)；早期未选纯 e2e 曾达 **`0.489`**！
- **Public LB**: `0.551`（**主动放弃了 `0.569` 公榜最高分的公共底座融合版——该版 Private 仅 `0.427`！**）
- **Writeup Title**: *2nd Place: An End-to-End Spectrum-to-SMILES Model*
- **Original Link**: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/2nd-place-an-end-to-end-spectrum-to-smiles-model
- **Open-Source Repo (MIT)**: https://github.com/kllee0723/enveda-CASMI26-molecule-id-mass-spectra
- **Raw Copy**: [`../raw/rank02_2nd-place-an-end-to-end-spectrum-to-smiles-model.md`](../raw/rank02_2nd-place-an-end-to-end-spectrum-to-smiles-model.md)

## 核心技术架构（四阶段端到端生成式范式）

1. **阶段 1 — 用真实谱图重训 GLACIER（大规模高质量前向模拟器）**：
   - 从合规开源 MassSpecGym GLACIER 权重出发，用 MAGMa 碎片树（depth 3 → depth 4）标注官方 `1.4M` 谱图（抽取 `2.5M` 训练样本，含 `0.78M` timsTOF + 多加合物/脱水 + Set-based 合并多 CE），最后阶段上采样天然产物样例谱图。
2. **阶段 2 — 海量合成数据引擎（2,900 万模拟谱 × 600 万分子）**：
   - 覆盖 PubChem 邻域（按 Tanimoto 分层）、过滤后的 COCONUT 及其 PubChem 邻域、NP-like PubChem 和 LOTUS。
   - **Acquisition Plan（真实采样计划）**：按化学性质决定模拟加合物与碰撞能量（如酸类给 `[M-H]-`，使用 20/40/60 eV 或阶梯能量），并严格剔除验证集分子及其专属邻域防泄漏。
3. **阶段 3 — 重训 FPNet（3,150 万谱图，93% 模拟）**：
   - 从零训练预测 10k-bit 指纹与谱图-结构联合嵌入：三目标联合损失（`±10 ppm` 对比损失 + per-bit 指纹损失 + 元素计数损失）+ 同式 PubChem 硬负例 listwise 排序微调。
4. **阶段 4 — 多编码器 + `Qwen3.5-0.8B` 端到端 Spectrum → Formula → SMILES**：
   - **4 个生成模型**：1 个 `DreaMS` 编码器主力 + 3 个自研 Peak Token 编码器（32 频正弦 `m/z` 与中性丢失 `0.002–2000 Da` + 强度）。
   - **Prompt / 输出设计**：输入中性质量、极性、50% 概率给分子式、最多 4 张带加合物/CE 信息的谱图与仪器类型；输出先给分子式再给 SMILES（50% 规范 SMILES + 50% 随机 SMILES 防止死记硬背），词表精简至 `871` tokens，FP32 权重 + BF16 autocast 训练。
   - **Class 3 实证核验**：在线上将全部命中 PubChem/COCONUT/候选池的候选替换为哑元 `C`，纯生成模型仍在公私榜**双双拿下 `0.069`（占当时总分 14%）**——铁证证明真实测试集有大量全库不存在的全新结构！
5. **推理流水线（2×T4 `< 9h`，全量跑完无截断）**：
   - 多模型投票 + 峰解释度 + 分子式先验 + 加合物物理校验 → 留 Top-3 分子式；
   - 主力模型对 Top-3 分子式采样 `160/64/32` 条 SMILES（另 2 模型各采样一半）；
   - 同式 PubChem 扩池：Top-100 指纹近邻 + Top-300 FPNet 检索；
   - **简洁线性融合打分（绝不锁 Rank-1）**：`key = 12.5·share' + 2·[in DB] + 0.25·pop + Σ w_m·z(log P_m) + 1.5·z(GLACIER) + 1.0·z(FPNet)`（仅当 `top_share ≤ 0.3` 时启用 FPNet），Pick 1 额外加 `0.5·z(1/(rank+1))` 来自合规重建检索栈。

## 关键避坑与证伪
- **弃 `0.569` 选 `0.551` 的终选教科书**：所有融合原公共 `0.531` 栈的提交 Private 掉 `0.06–0.17`（全落在 `0.36–0.45`），而纯自研 e2e 仅掉 `0.03–0.07`（全落在 `0.46–0.49`）。截稿前 3 天发现原公共栈缺少训练代码且含 NIST 行，果断舍弃公榜最高分，一举拿下 **#2**！
- **被证伪方向**：把分子式投票采样加入候选池（`0.644→0.620` 噪声干扰）、用 GLACIER 重排融合 Top-3（本地 `+0.03` 但公榜 `0.504→0.493`）、Test-Time Training（强模型无效 `0.275→0.276`）、更大解码器 `Qwen3.5-2B`（变差且慢 2×）、纯 `[M-H]-` 负离子专模（无稳定增益）。
