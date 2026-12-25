# #6 Solution Note: Kamil Machalica (Solo) — `0.455 Private` (未选单池 `S109` 达 `0.483`!)

- **Final Rank**: **#6 (Solo Gold, of 7,425 teams)** | **Private LB**: **`0.455`** (`S119`, `Public 0.475`)；**未选的 `S109` 达 `0.483 Private`**（`Public 0.467`，原本可拿第 3 名！）
- **Writeup Title**: *6th Place | Two Writers, Three Judges and 25 Guesses per Molecule*
- **Original Link**: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/25-guesses-two-final-picks-6th-place
- **Open-Source Repo (MIT)**: https://github.com/machalx/casmi26-reproduction
- **Raw Copy**: [`../raw/rank06_25-guesses-two-final-picks-6th-place.md`](../raw/rank06_25-guesses-two-final-picks-6th-place.md)

## 核心架构：100% 零第三方权重 — 双 Writer + 正向碎片生成器 + 三逆向净支持 Judge

1. **纯净从零训练（Zero 3rd-party checkpoints）**：严格审计并剔除 `GNPS-NIST14-MATCHES`、`BMDMS-NP`、`SUMNER`、`BIRMINGHAM`，所有神经权重全部自训，2×T4 推理仅 **`~2.9–3.1 小时`**。
2. **Round-Trip Encoder (RTE)**：同时输出候选指纹/分子式/单键断裂打分与 `256-dim` 独立谱图向量（供类似物检索、Writer 条件化与 Judge 使用）；`[M+H]+` 谱权重给 `[M+Na]+` 的 4 倍。
3. **双 Writer + 特殊加合物专模（4L Peak Encoder + 6L SMILES Decoder, d=384, 6H）**：
   - **`FP4`**：读谱图 + 分子式 + 4 个预测指纹 token + 4 个 RTE token；
   - **`WR1`（类似物引导 Writer）**：额外注入最多 4 个实测谱类似物 + 4 个库类似物（含 NP 专用槽），训练期随机 15% 整块丢弃防依赖。在 Organizer 154 timsTOF 集上纯 Writer MRR 从 `R4-50 (0.2723)` → `FP4 (0.3838)` → **`WR1 (0.4316)`**，两者合并 Top-25 命中数达 `124/154`！
   - **化学合法性掩码解码**：解码时直接屏蔽非法化学步骤，跨谱平均 token log-prob。
4. **正向碎片生成器 + 三逆向"净谱图支持度" Judge**：
   - **正向模型**：图 Transformer 预测 1–2 键断裂 + H 转移 + 中性丢失强度分布（`10-adduct` 仅作无 `[M+H]+/[M-H]-` 时的兜底，混谱加权反而掉分）。
   - **核心创举 — 净谱图支持度（Net Spectral Support）**：对任意完整 SMILES 计算 `mean_scan_log_prob(SMILES) - formula_only_log_prob(SMILES)`（把峰/FP/RTE 全部遮住作为先验基线减掉！），天然消除分子复杂度与流行度偏置！三个 Judge（`FP4` + 3,000 步判别微调 `FP4` + `10-adduct` 解码器）在 4,538 案例上稳步叠升。

## 最痛也最经典的终选教训
- 作者选了 `S118 (0.450)` + `S119 (0.455)`，两者共享全部 12 个神经权重、**Rank-1 重合度高达 `98.1%`**（等于把 2 个终选槽押在同一份预测上！），而单池 `S109` 与 `S119` Rank-1 重合度仅 `72.8%` 且有 42 个独有 Rank-1 命中，最终 **`S109` 飙到 `0.483 Private`（+0.028）**！
- 同时作者的公共模型测试 `S80`（基于 Özer v4b）拿到 `0.513 Public` 却崩到 **`0.359 Private`**，再次印证公共栈的剧烈公榜过拟合。
