# #18 Solution Note: 赞美愚者 — `0.438 Private` (`Public 0.443 → Private 0.438`)

- **Final Rank**: **#18 (Gold)** | **Private LB**: **`0.438`** (`Public 0.443` — 几乎零震荡！仅掉 `-0.005`！)
- **Writeup Title**: *18th Place Solution: Forward Models + Peak-Level Re-Ranking*
- **Original Link**: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/18th-place-solution-forward-models-peak-level-r
- **Open-Source Repo**: https://github.com/chronoscop/Enveda-CASMI-2026
- **Raw Copy**: [`../raw/rank18_18th-place-solution-forward-models-peak-level-r.md`](../raw/rank18_18th-place-solution-forward-models-peak-level-r.md)

## 核心打法：100% 从零训练（零外部预训练权重）+ 5 正向家族 + `XENC-M` 峰级轴向精排

1. **精准误差诊断**：缺失候选极少（PubChem-only 仅 `2.6%`，外部 NP 仅 `8.2%`），**`94%` 的库内 Class-2 失误是同式异构体**，且实测谱图能区分其中 `62–68%` 的错误对 → 全力主攻**正向裂解 + 峰级异构体证据建模**！
2. **零外部预训练权重，纯官方 `train.parquet` 从零训练**：
   - **5 大正向模型家族**：ECFP4 GrAFF-MS 风格 MLP (`ML48` 48-ep)、8 层 512d GNN (`GNN-long` 24-ep)、10 层 768d GNN (`L768`)、`FragForward`、`FF-L24`（修复继承的 8-ep 欠训练直接推高 Public `0.420→0.438`）；
   - **逆向指纹模型**：Spectrum→FP Transformer `M2` + 从零训宽指纹 `Model C`；
   - **85 特征排序栈**：LGBM `rank_xendcg` + 24-ep Listwise MLP × `{M2, Model C}`，修复 PubChem IK14 与官方互变异构键不匹配 Bug 直接 `+0.0088` CV；
   - **`XENC-M` 峰级轴向 Cross-Encoder（仅 `0.17M` 参数，5 折 × 3 种子 = 15 模型）**：在可移动 Top-50 候选 × `(CLS + 64 实测峰 + 24 预测未匹配峰)` 上做 2 层轴向注意力，固定全部 `274,195` 训练库结构。**发现并封杀 `AUC 0.994` 的 timsTOF 捷径**：因 timsTOF 训练权重 93% 是 `Enveda-180` 合成物，丢掉仪器/CE 输入并将 `Enveda-180` 降权 `13.5%→5%` 后，`XENC-M` 在外部 1,192 分子上净涨 `+0.01427`、在真菌天然产物 `MycoMSBase` 暴涨 **`+0.0357`**（打乱谱安慰剂测试 `-0.00315` 验证无捷径）！
   - **终局域偏移校准（Final B `0.438` vs Final A `0.409`，净赚 `+0.029` Private！）**：timsTOF 先验缩放 `κ=0.75` + 生成候选 EM 标签偏移校正 + **拆除 `s* ≥ 0.8` 门控并加回偏置**。
3. **验证科学典范**：除 5-fold 联合并查集结构隔离外，额外引入 **External v2 (`800`) + CASMI 2022 (`392`) + MycoMSBase (`161` 真菌 timsTOF NP)** 三大外部盲测集 + **打乱谱图安慰剂对照**，直接戳穿了"把重排器输出喂回排序器（CV 假涨 `+0.0162`，安慰剂竟也涨 `+0.0069`！）"的隐形泄漏！
