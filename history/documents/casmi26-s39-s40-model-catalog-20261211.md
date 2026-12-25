# CASMI26 S39 / S40 模型目录与使用说明

> **版本**: `2026-12-11 23:40 CST`  
> **状态**: 本地 artifact catalog；不代表部署放行。当前 `HOLD_PENDING_P0_P1_FIXES`。  
> **线上状态**: S39 bundle 已上传并 `ready`；S39/S40 kernel 尚未 push；未发生正式 submit。  
> **指标口径**: 下文 `MRR@25` 首先是本地 P0 OOF/机制评测，不等于公开 LB。E1 kernel 标题中的 `0.541` 已被 live-score 复核否决；精确 kernel 当前 Public LB 为 `0.456`。

---

## 1. 一分钟概览

- **S39 模型家族**是新的候选召回器：`S38-SpecBiEnc-NP4 + S39-DreaMS-NP4` 双范式 whole-database retriever。它从约 `901,859` 个 BioNP/PubChemLite 小分子中扩充候选，再由 G1 修改 Rank-2..25；可选的 G6 在严格跨范式门槛下救援 Rank-1。
- **S39a/S39b** 是把该检索器挂到纯 `0.531` 公开栈上的旧 notebook 候选；两者只差 G6 开关，当前要求字节级保持不动。
- **S40c/S40d** 是新的组合候选，不是新的神经网络权重：把同一 S39 retriever 插到 public `E1-541` 的 STRAT 与 E1 多谱裁决之间。S40c 开 G6，S40d 关 G6。
- 当前本地点估计：**S40c 主攻，S40d 防守**。数据集上传已完成并 `ready`；但代码仍有 E1 fail-closed、checkpoint/pool 哈希门禁、G6 缺失 MetFrag 行为和缓存溯源等 preflight 问题，尚不批准 kernel push 或 submit。

---

## 2. 名称边界

本目录区分三类对象：

1. **训练权重 / model checkpoint**：S38 与 S39 的 `.pt` 文件。
2. **推理组件**：DreaMS backbone、MultiFP pool、G1/G6/MetFrag-lite overlay。
3. **提交候选 notebook**：S39a/S39b/S40c/S40d。它们属于候选组合，不是新训练出的单一模型。

不要把 S40c/S40d 当作两套新神经网络；它们的完整神经部分仍是同一组 S38 2-seed + S39 2-seed + DreaMS backbone。

---

## 3. 架构关系

```text
官方零 NIST DreaMS GeMS SSL backbone
                │
                ├── h_prec + h_frag (各 1024d)
                │             │
                │      S39-DreaMS-NP4 adapter
                │      (Polarity-FiLM + 27-adduct metadata)
                │             │
MS/MS query ────┤             ├── S39 spectrum embedding ─┐
                │             │                            │
                └── S38-SpecBiEnc ×2 seeds                 ├── 50/50 z-score
                              │                            │   cross-paradigm
 MS/MS query ─────────────────┴── S38 spectrum embedding ──┘
                                                           │
 901,859-molecule MultiFP pool ── molecule embeddings ─────┤
                                                           ▼
                                        canonical-IK14 union + ±15 ppm
                                                           │
                                                           ▼
                                       G1: KEEP1, rerank R2..25
                                                           │
                                                           ▼
                                  G6 optional: guarded Rank-1 rescue
                                                           │
                                                           ▼
                               public E1 multi-spectrum adjudication
                                      (only in S40c / S40d)
```

---

## 4. 部署权重清单

生产 bundle handle 为 `intoxicatinglips/casmi26-s39-dual-whole-db-bundle`，已于 2026-12-11 上传并 `ready`。Kaggle 远端为 15 个 artifact、`990,879,453` bytes；本地源 bundle 为 16 文件（含 `dataset-metadata.json`）、`990,876,220` bytes。上传回执见 `experiments/s39_dreams/upload_receipt.json`。

| 文件 | 家族 / 角色 | 结构要点 | 参数量 | SHA-256 |
| --- | --- | --- | ---: | --- |
| `models/s38_w384l6_full_np4.pt` | S38 范式第 1 seed | width 384, 6 layers, 8 heads, embedding 256, Morgan-2048 | 12,892,810 | `68e3b4d535a9ca24ed7b8a79f972c2e03113a1b15f674b7be2ca7ba4e181bc5a` |
| `models/s38_w512l8_full_np4.pt` | S38 范式第 2 seed | width 512, 8 layers, 8 heads, embedding 256, Morgan-2048 | 27,885,066 | `9946002e92570d0fc8dfa90cac2af0ef3f72bf9cc45f229656da38a17ae97844` |
| `models/s39_full_v2_h1024_s42.pt` | S39-DreaMS seed 42 | H1024, embedding 512, MultiFP-3238, dropout 0.15 | 20,970,470 | `7e144ad39bdba0789b39e649247a480b6240e8165a0706172f1c5d2c6bc5266e` |
| `models/s39_full_v2_h1280_s137.pt` | S39-DreaMS seed 137 | H1280, embedding 512, MultiFP-3238, dropout 0.18 | 29,485,030 | `0c46112ec9fb10f086fdf230fc056f87589126fcaac5e77da84d48c4cd8dd75a` |
| `models/dreams_backbone_fp16.pt` | 官方 DreaMS SSL 推理 backbone | 95,555,378 params, 内嵌 source SHA | — | `316cb417f2885cbcf10adcbfbebe444dc541b5ba2ab999b0869e89ce6b11f9bd` |

### DreaMS 合规与来源

- 官方 Zenodo record：`10997887`
- 原始 `ssl_model.ckpt` SHA-256：`4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef`
- 代码 commit：`pluskal-lab/DreaMS@dbec3a0b514a99e5056cfccde4559fda8cfe8129`
- 严格 Zero-NIST；只使用官方 GeMS SSL backbone。
- FP16 推理 backbone 与 FP32 的 `h_prec` / `h_frag` 最小 cosine 均为 `1.0`。

### S38 companion 配置

两个 S38 都是全训练集 full refit，`fold=-1`，`60 epochs × 500 steps`，batch 512，hard negatives 32，negative pool 128，NP 4×。

- `w384l6`: seed `20261023`, lr `3e-4`, temperature `0.1`, FP score weight `2.0`.
- `w512l8`: seed `20261024`, lr `2.5e-4`, temperature `0.1`, FP score weight `2.0`.

S38 model 由谱图 Transformer tower 和 Morgan-2048 molecule tower 组成，输出归一化 embedding，并以 reciprocal 形式联合 spectrum、metadata/adduct 与 fingerprint score。

---

## 5. S39-DreaMS-NP4 模型介绍

### 5.1 表征

- DreaMS backbone 冻结；每个谱提取 precursor token `h_prec` 与 fragment-mean token `h_frag`，各 1024 维。
- 两个输入 token 分别 LayerNorm，再拼接进入 adapter。
- 27-adduct embedding + masked CE、precursor 与 polarity metadata 生成 condition。
- 两个 `PolarityFiLMResidualBlock` 对正负极性分布偏移做条件化修正。
- molecule tower 输入 `MultiFP-3238`：
  - Morgan radius 1, 1024 bits
  - Morgan radius 2, 2048 bits
  - MACCS 166 bits，去掉常数 bit 后为 166
- spectrum 与 molecule 都投影到 512 维单位球，contrastive temperature 为 `0.07`。

### 5.2 训练配方

- 最终两 seed 均为 `fold=-1` full refit，`50 epochs × 400 steps`，batch 1024。
- hard negatives 32，negative pool 128，NP 4× oversampling，aux FP bit-mask loss weight `0.25`。
- 训练期 polarity-balanced sampling：
  - H1024 seed 42：negative spectrum probability `0.35`，dropout `0.15`，lr `8e-4`。
  - H1280 seed 137：negative spectrum probability `0.40`，dropout `0.18`，lr `7e-4`。
- 实际检索打分只使用方法 cosine；`fp_score_weight=0`，避免同一个 FP 表征被三重计分。
- 两个 full refit 均保存第 50 epoch 最终模型。`fold=-1` 没有验证集，因此 `training_result.json` 中 `best_epoch=0 / best_composite=-1` 是“无 validation”占位，不是训练失败。

### 5.3 质量审计

- Full-v2 H1024 / H1280 embedding effective rank：`[23.4, 23.5]`，确认早期 queue collapse 问题已经消失。
- Full refit 与 Fold-0 在 `test.parquet` 池上的 bridge Spearman：`0.8911`。
- 400-molecule local dry-run：
  - S40c/G6 路径 `51.1s`
  - 峰值显存 `1.55 GB`
  - `204` unlocked molecules
  - `20,055` unique scored candidates
  - `g1_changed=199`
  - `g6_fired=18`
  - `g6_vetoed_mf=1`
  - `timed_out=false`

---

## 6. Whole-DB pool 与推理 overlay

### 6.1 Pool

- 总分子数：`901,859`
- BioNP：`547,478`
- PubChemLite-only：`354,381`
- 质量范围：约 `40–1600 Da`
- E180X Tier-A veto：`182,937`
- Packed MultiFP shape：`(901,859, 405)` uint8，约 `365.25 MB`
- 抽样 bit-identity：`10,000/10,000` 一致
- Pool 中没有 train-only key，也没有 E180X Tier-A。

### 6.2 候选窗口

- 每条 query 使用谱图推导 neutral mass 的 median。
- 对 `lib_max >= 0.85` 的高置信 R1 命中估计逐极性系统 ppm offset；该过程不使用 truth。
- 窗口为 measured offset ±15 ppm。
- `lib_max >= 0.80` 的分子直接锁定，不进入 S39 改写。
- pool 与 base list 合并后按 canonical InChIKey14 去重。

### 6.3 S38 + S39 融合

- S38 2 seeds 与 S39 2 seeds 分别对候选做 per-molecule z-score，再等权平均。
- dual score：`0.5 * z(S38) + 0.5 * z(S39)`。
- 多谱 molecule score 与部署一致，使用每个谱的 embedding 均值，而不是只在单谱上验证。

### 6.4 G1：KEEP1 的 Rank-2..25 扩容

- 保留原 Rank-1。
- 新候选与 R2..25 做 Hybrid Z-RRF。
- `mg_g1=0.25`，MetFrag-lite weight `MFw=0.20`，`sym_bp=0.00`。
- 最多输出 25 个 canonical identity 唯一候选。

### 6.5 G6：稀疏 Rank-1 救援

仅当以下条件同时成立时允许新候选接管 Rank-1：

- `d38_r1 > 1.2`
- `d39_r1 > 1.2`
- 相对原 Top-5 的 `d38_top5 > 0.2`
- 相对原 Top-5 的 `d39_top5 > 0.2`
- MetFrag veto：新候选不差于原 Rank-1 超过 `0.05`

G6 不是无条件 Top-1 re-ranker，而是一个低触发率、双范式一致、物理评分复核的 rescue。当前代码仍有一个 preflight 缺陷：MetFrag 分数缺失时会被当作通过，应改为 abstain。

---

## 7. 验证权重与生产权重必须区分

以下 checkpoint 只用于 OOF、Fold-1 confirmation、bridge 或 replay，**不得替代 bundle 内 full-v2 部署权重**：

| 目录 | 用途 | 说明 |
| --- | --- | --- |
| `experiments/s39_dreams/s39_f0_v2_h1024_s42/` | Fold-0 H1024 验证 | `best_validation_model.pt` best epoch 30；`last_model.pt` epoch 50 |
| `experiments/s39_dreams/s39_f0_v2_h1280_s137/` | Fold-0 H1280 验证 | best epoch 25；last epoch 50 |
| `experiments/s39_dreams/s39_f1_v2_h1024_s42/` | 独立 Fold-1 confirmation | H1024 seed 42，best epoch 40，last epoch 50 |
| `experiments/s39_dreams/s39_f0_mfp_h1024_s42/` | 历史 pre-v2 H1024 | temperature 0.1、lr 5e-4、queue 4096；不是部署版本 |
| `experiments/s39_dreams/s39_f0_mfp_h1280_s137/` | 未完成的历史配置 | 只有 epoch 5 best checkpoint，无 config；不得部署 |

Fold-1 单 seed H1024 confirmation：

- `all MRR@25 = 0.7176`
- `NP = 0.5537`
- `timsTOF = 0.7709`
- `negative = 0.5793`
- S38/S39 median Spearman `0.6447`
- median Top-25 Jaccard `0.4706`

这些是独立泛化证据，但不是线上 LB。

---

## 8. 提交候选目录

### 8.1 S39a / S39b：纯公开 0.531 底座 + S39

| 候选 | 机制 | 用途 | notebook SHA-256 |
| --- | --- | --- | --- |
| S39a | G1 + conservative G6 | 旧主推，保留不动 | `07d6e692483c93cc01fe8eefdd190107c9eaebbc905ade8952e26ebd92417fd8` |
| S39b | G1-only | 旧 Rank-1 防守对照，保留不动 | `76feee8e5a87f6d76a95946a9d8323d75328f19f91db824faeed4271c481893c` |

状态：本地构建与 bundle dry-run 完成；S39 数据集已上传并 `ready`，但 S39 kernel 未 push、未 submit。S40 孵化要求这两个旧候选保持字节级不变。

### 8.2 S40c / S40d：E1-541 底座 + S39

Public base：`swx7ppj/casmi26-e1-multispectrum-adjudication-541`，base notebook SHA `e9e44375c5f1fd5bb65db9389ecdca7c04d846b6670de48a3852b42b3baa5495`。**该 base 已被否决**：标题写 `0.541`，但 Kaggle Search API 对精确 kernel 的 live Public LB 为 `0.456`。Fold-safe v1 E1 replay 在 `269` 个未见 P0 分子上仅为 `+0.00186`，95% CI 跨零，无法支持 `0.541`。

| 候选 | 机制 | 定位 | notebook SHA-256 |
| --- | --- | --- | --- |
| S40c | E1-541 + S39 G1+G6 | 进攻版主候选；允许稀疏 Rank-1 rescue | `27767ac4cd716fb0b8d54b2149ee22a45b86543c6e720083f7b2c86db15994ca` |
| S40d | E1-541 + S39 G1-only | 保守版 fallback；严格保持 S39 原 Rank-1 | `13ade4a87985cd1619ecf23d1e4e6914f0b1ea9f33aa3c0c1d758fa0d1fec39c` |

S40 的插入位置：STRAT 之后、E1 adjudication 之前。两者功能源码只差 `S39_ENABLE_G6` 与 tag。

状态：`not_ready_pending_preflight_fixes`；S39 dataset create 已完成且 `ready`，kernel push `0`、submit `0`。

---

## 9. 当前证据表

### 9.1 S39-only P0

数据：Fold-0，`1,321 molecules / 6,107 spectra`。

| 配置 | MRR@25 | Δ vs base | 95% CI | 原 R1 丢失 |
| --- | ---: | ---: | --- | ---: |
| Base | `0.6227208540` | — | — | — |
| S40d / G1-only | `0.6445063133` | `+0.0217854592` | `[+0.0165858844,+0.0274289002]` | `0/713` |
| S40c / G1+G6 | `0.6490483269` | `+0.0263274729` | `[+0.0195727419,+0.0337758271]` | `0/713` |
| S40c − S40d | — | `+0.0045420136` | `[+0.0018925057,+0.0076961898]` | — |

G6 在 P0 上触发 `29` 次，MetFrag veto `7` 次，产生 `12` 个新 R1 命中且没有损失原 R1 命中。

### 9.2 Joint E1 runtime-faithful mechanism surrogate

实际部署路径只使用 S39 产生之前已有的 E1 score cache；新增到 Top-25 的 S39 候选通常没有 E1 分数。

| 配置 | MRR@25 | Δ vs base | 95% CI | 新 R1 / 原 R1 丢失 |
| --- | ---: | ---: | --- | --- |
| E1 only | `0.6321833824` | `+0.0094625284` | `[+0.0030280091,+0.0155185466]` | `47 / 22` |
| S40d + E1 | `0.6554828462` | `+0.0327619922` | `[+0.0233152746,+0.0422271192]` | `61 / 32` |
| S40c + E1 | `0.6600248598` | `+0.0373040058` | `[+0.0269316689,+0.0477589300]` | `73 / 32` |
| S40c+E1 − S40d+E1 | — | `+0.0045420136` | `[+0.0018925057,+0.0076961898]` | — |

`union_cache` 的 S40d+E1 `0.6577538530`、C−D `+0.002271 [-0.000126,+0.005047]` 只是“如果新候选也能被 E1 打分”的乐观敏感性分析，不是部署路径。

---

## 10. 选择与使用边界

### 推荐理解（在 E1 base 纠偏之后）

- **要最大召回上限**：保留 S40c 的机制，但必须先把 S39 overlay 重新挂到可信的 `0.531` base，或把 E1 做成独立受控 branch。
- **要最干净的 KEEP1 语义**：保留 S40d 的机制；当前挂载的 E1-541 base 已被 live `0.456` 否决，不能原样使用。
- **要复现旧候选**：S39a/S39b，保持 byte-identical。
- **要复现训练和 OOF**：只使用 Fold-0/Fold-1 checkpoint。
- **要离线 T4 推理**：只使用 `s39_full_v2_*` 两个 full refit 与 bundle 中两个 full S38。

### 不要做

- 不要用 `best_validation_model.pt` 替代 full-v2 部署权重。
- 不要把 `s39_f0_mfp_*` 历史 checkpoint 混入 2-seed production ensemble。
- 不要把 `union_cache_results` 当成实际 E1 会重新打分 S39 新候选。
- 不要在 preflight 未关闭前 push kernel 或 submit；bundle 内容若变化，使用受控的新 dataset version，不要重复 create。
- 不要修改 S39a/S39b；S40 孵化合同要求其哈希保持不变。

---

## 11. 当前发布门禁

Manifest 状态：`not_ready_e1_base_rebuild_required`。  
Readiness：`BLOCKED_E1_BASE_REBUILD_REQUIRED`。

未关闭项：

1. E1 rerun 顶层调用缺少部署级 fail-closed wrapper。
2. S38/S39 checkpoint 与 pool 缺少运行时完整 SHA 门禁。
3. G6 在 MetFrag 分数缺失时应 abstain，而不是 promotion。
4. joint replay cache 未绑定 checkpoint、query、evidence 与 scorer 哈希。
5. 400-molecule notebook-faithful wrapper + E1 尚未端到端 replay。

Bundle 本身已通过：

- Kaggle 上传状态 `ready`，远端 15 个 artifact 的文件名和 byte size 全匹配
- `manifest.json`、`pool_manifest.json`、核心 overlay 源码的远端 SHA-256 抽查全匹配
- 15 个数据文件逐个 SHA-256 与 manifest 一致
- 总计 `990,876,220` bytes
- 无软链接、无 `__pycache__`
- DreaMS source SHA 正确
- Shot #1/#2 旧候选哈希未变

---

## 12. 持久化来源

- 模型 / 数据集 manifest：[manifest.json](file:///root/autodl-tmp/enveda-casmi-2026/datasets/casmi26-s39-dual-whole-db-bundle/manifest.json)
- Bundle 验证：[final_bundle_verification_report.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s39_dreams/final_bundle_verification_report.json)
- S38/S39 训练代码：[train_s39_dreams_adapter.py](file:///root/autodl-tmp/enveda-casmi-2026/scripts/train_s39_dreams_adapter.py)
- S39 model code：[s39_dreams_backbone.py](file:///root/autodl-tmp/enveda-casmi-2026/datasets/casmi26-s39-dual-whole-db-bundle/src/s39_dreams_backbone.py)
- overlay / G1 / G6：[s39_dual_whole_db_postproc.py](file:///root/autodl-tmp/enveda-casmi-2026/datasets/casmi26-s39-dual-whole-db-bundle/src/s39_dual_whole_db_postproc.py)
- S39-only replay：[p0_s39_replay_report.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s40_candidates/p0_s39_replay_report.json)
- Joint E1 surrogate：[p0_joint_e1_surrogate_report.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s40_candidates/p0_joint_e1_surrogate_report.json)
- S40 manifest：[candidate_manifest.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s40_candidates/candidate_manifest.json)
- S40 experiment ledger：[experiment_ledger.csv](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s40_candidates/experiment_ledger.csv)
- 执行 handoff：[HANDOFF_TO_CDX_20261211.md](file:///root/autodl-tmp/enveda-casmi-2026/HANDOFF_TO_CDX_20261211.md)

---

## 13. 变更规则

后续新增 S39/S40 checkpoint、dataset version、candidate notebook 或线上分数时：

1. 在本文更新 artifact table 和状态，不覆盖旧 hash。
2. 新模型必须写明 fold、seed、结构、epoch、训练集角色、用途、是否部署。
3. 新指标必须标明是 P0、Fold-1、400-mol dry-run、public LB 还是 private/终榜。
4. 任何上传、push、submit 都要记录 variant、version、时间、状态和 receipt。
5. 发布状态只能在 code preflight 与 Kaggle commit audit 都通过后，从 `HOLD` 升级。
