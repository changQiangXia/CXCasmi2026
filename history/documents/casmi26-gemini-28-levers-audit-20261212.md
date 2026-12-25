# Gemini 28-Lever Brief — 来源固化与证据审计

日期：2026-12-12

## 原始输入

- 原文：`documents/casmi26-gemini-28-levers-raw-20261212.txt`
- 原附件：
  `/root/.codex/attachments/41d18c6c-73a8-4496-aef4-674f6cfdb346/pasted-text-1.txt`
- 字节数与 SHA-256：
  - bytes：`21,349`
  - lines：`70`
  - sha256：`2b415f6e3d60301790ad0bfafad310c54bfae06add2fe7cd2a26bb6358e4b97f`

该原文视为用户提交的研究假设，不改写。

## 在线一手来源核验

### 已确认存在

- FOAM：
  - `Generative structural elucidation from mass spectra as an iterative optimization problem`
  - arXiv `2602.07709`
  - Formula-constrained graph genetic search + forward spectral simulation。
  - MassSpecGym 上 DiffMS + 1 generation FOAM：
    - Top-10 exact match：`4.25% -> 10.28%`
    - MCES@Top-10：`11.68 -> 6.06`
    - Tanimoto@Top-10：`0.39 -> 0.53`
  - **但 Top-1 exact match 从 `2.30%` 降到 `1.50%`。**
  - 结论：Top-10 recall 机制真实，但前插风险很大，只能作为候选池扩充，
    不能直接替换高置信头部。

- FRIGID：
  - arXiv `2604.16648`，diffusion-based molecular generation conditioned on
    fingerprint and formula；论文存在。

- MARLIN：
  - arXiv `2607.04774`，不依赖 ground-truth formula，使用 mass-shell constraint。
  - NPLIB1 formula-unknown Top-1 exact match 为 `16.9%`。

- MS-GPT：
  - arXiv `2607.23607`，active-bit density band posterior querying。
  - 论文版本间数字有变化；v2 摘要报 NPLIB1 `17.1%/27.6%`、
    MassSpecGym `10.2%/13.2%`（Top-1/Top-10）。
  - 更晚的独立复算/修正报告给出不同结果，不能把单一论文数字当作本赛题
    的可迁移分数。

- FLARE：
  - bioRxiv `2026.01.27.702086`
  - 双向 peak-node / atom-peak alignment 存在，属于高成本训练路线。

- MassSpecGym in the Wild：
  - arXiv `2606.19624v2`
  - `17/26` 篇论文存在审计问题（v1 摘要为 `18/26`，版本间有变化）。
  - 确认 batched MIST / DiffMS 的 padding mask bug：
    原始 `attn += attn_mask` 没有把 padding 置为 `-inf`。
  - 确认 random / candidate-order / SMILES syntax shortcut 风险。

- Enveda-180：
  - Zenodo `21211983`
  - `1,158,293` curated MS/MS records，median normalized spectral entropy
    `0.44`；该数据事实成立。

### MIST-CF Formula 口径纠正

此前把 `Train samples` 误读成“训练样本上的准确率”。根据
MassSpecGym in the Wild arXiv `2606.19624v2` 附录 A.2.3 的说明，
Table 8 三行都在 **test spectra** 上评测；左列 `MIST-CF training setup`
描述的是模型允许使用哪些样本训练：

| Training setup | Top-1 | Top-5 |
|---|---:|---:|
| Train only -> test | 50.5% | 73.2% |
| Train + test -> test | 59.0% | 80.5% |
| Test only -> test (leaky upper bound) | 66.5% | 84.0% |

因此合规基线是 `50.5% / 73.2%`，`66.5% / 84.0%` 是故意在测试谱上训练
的泄漏上界。Top-K formula 的真实下游增益也远小于其准确率增幅：论文中
合规 MIST-CF Top-5 分子式 element-wise max 的检索 Hit@1 仅从
`32.14%` 到 `32.36%`（`+0.22` 个百分点），因为错误分子式引入了更多
伪同质量异构体。

### 已过时或矛盾的竞赛事实

- 原文写公开榜首约 `0.573`；实际 live snapshot 已到 `0.591`。
- 原文的 28 条建议不是本队实测结论，只能作为 hypothesis bank。
- 任何“公开前端”数字都必须重新过 exact-version replay；此前已经发现
  MASS-TOP8 与 PubChem-return 均不能迁移。

## 本地可执行性分级

### Tier A — 现有 artifacts 可直接证伪

1. **条件式 Rank-1 unlock / margin gate**
   - 当前 C01 KEEP1 OOF：`0.569725`。
   - 同一 C01 分数解除 KEEP1 的初步 headroom：`0.625573`
     （尚未做四 seed 稳定性确认）。
   - 这是目前最大、最便宜的差分，优先预注册并做多 seed/分组复核。

2. **谱图质量 / CE / 峰数上下文特征**
   - P0 已有每分子 query spectra、峰数、强度、熵与 CE 信息。
   - 可在 CPU 上加入 C01 LambdaRank，做同折增量实验。

3. **全局 Rank-1 唯一性 / 冲突去重**
   - test molecules 结构互不重复；可以构造全局 assignment / greedy UNQ。
   - 需要同时验证 duplicate Rank-1 的数量与 truth coverage。

4. **Rank-2..10 MMR 多样性**
   - 现有候选 SMILES 足够计算 ECFP4 Tanimoto。
   - 风险是通过牺牲真实近邻换取假多样性，必须先过 paired OOF。

### Tier B — 需要新数据或较长训练

- Top-K formula posterior 联合召回。
- timsTOF GLACIER fine-tune。
- FLARE-style peak-atom local alignment。
- FOAM graph genetic generation。
- Delta-m analogue tailoring / known biotransformation enumeration。

### Tier C — 当前不进入执行

- 直接调用 MS-GPT / FRIGID / MARLIN 生成器：权重、数据和 9 小时 runtime
  均未在本环境闭环。
- 两个 final submissions 的线上组合：在没有新候选通过 OOF 门禁前不占用
  提交额度。

## 本轮执行原则

- 不因论文 SOTA 直接进入生产。
- 一次只改一个主变量；所有 local gain 必须给 paired bootstrap CI 和 5-fold
  scaffold wins。
- Rank-1 改动必须额外报告 base Rank-1 wins / losses，而不是只看总 MRR。
- 不改变线上 dataset、kernel 或 submission，除非用户再次明确批准。

## 首批实验

1. C01 全量 Rank-1 unlock 的四 seed 复核。
2. Library-confidence + score-margin 条件门控。
3. Spectral-quality / collision-energy 上下文增量。
4. 全局 Rank-1 冲突去重与 MMR 多样性。

结果将写入独立 `experiments/s52_candidates/` 台账和候选 manifest。

## 执行结果

- Rank-1 full unlock：四 seed 平均 `+0.057809`，全部 seed `5/5` folds。
- Rank-1 margin gate：四 seed 平均 `+0.058310`，全部 seed `5/5` folds；
  Rank-1 losses 从 `30-32` 降到 `13-15`。
- Spectral-quality context：`-0.000261`，KILL。
- Global Rank-1 uniqueness：`-0.001304`，KILL。
- ECFP4 MMR：`-0.000138`，KILL。

由 margin gate 孵化出 **S52a**：

- 报告：`experiments/s52_candidates/S52_RANK1_GATE_REPORT.md`
- manifest：`experiments/s52_candidates/s52a_candidate_manifest.json`
- 400-molecule dry-run：PASS，77 次 Rank-1 gate fired，VRAM `1.39 GB`。

状态：`LOCAL_READY_PENDING_UPLOAD_APPROVAL`；未上传、未 push、未提交。
