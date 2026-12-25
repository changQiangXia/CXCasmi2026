# Model & Experiment Catalog (S1 – S56, Dec 2–14, 2026)

本文档系统整理了我们在 **Enveda CASMI 2026** 全周期孵化、训练、评测与证伪的全部核心模型家族、候选池策略、融合机制与已封杀方向，方便日后按模型架构或物理假设快速复用与避坑。

![Our Final Wave-2 Architecture](../assets/diagrams/fig2_our_wave2_architecture.png)
*图：我方终局 Wave-2 系统全链路架构（左：输入质谱与纯净 `0.532` 底座；中：BioNP-547k 扩池 + 三大零泄漏独立模型家族；右：多通道 R1 议会、KEEP1 精排与失败自动回退）。*

---

## 一、自研/核心模型家族全景图

| 代号 / 家族 | 核心范式与架构 | 关键源码路径 | 核心特征与物理创新 | 0-Leak 验证与实证表现 |
|---|---|---|---|---|
| **`S1–S4` DreaMS-v2/v3 + FRNet** | MS2 预训练 Transformer 嵌入 + 分子指纹/碎片匹配 | `src/`, `scripts/` | 5-fold DreaMS-v3 (`0.912 AUC`) + FRNet + Gated-BioPrior + Top-10 Frechet | 早期独立底座，`S3-v3` Public `0.507` / **Private `0.382`** (`+0.012` vs `0.532`) |
| **`S7–S14` FLARE-v1/v2** | 原始峰 RawPeak 注意力 + 跨 CE 分层残差重排 | `src/`, `scripts/` | `120p` 原始峰输入 + `ce_strat` 有界共识残差（`KEEP1` 安全护栏） | `S12b` 在无 FIORA 下达 Public `0.526` / **Private `0.382`** |
| **`S15–S16` Dual-FIORA** | 外挂 FIORA-OS v1.0.0 正演模拟（Frozen + Cold-Decoy） | `scripts/` | Stepped-CE `prob_avg` + Pre-Merge PubChem Top-100 | Public 三连跌 (`0.526→0.521→0.510→0.503`)，但在独立底座上 Private 仍稳在 **`0.380–0.382`**；因 HCD 硬编码与 `6.23s/mol` 过慢被永久止损 |
| **`S18a / S19-H1P`** | **自研 8.5M 物理先验 Transformer (`float64` 质量亏损 + Evoformer 2D 质量差偏置 + 11-lib GRL)** | `src/s19_h1p_model.py` | 修复 `18.49%` 训练集与 `31` 条测试 `[M+CH2O2-H]-` 归零缺陷（29-adduct 覆盖 99.96%）；`float64` `3.9 mDa` 高倍频傅里叶 + 6 基 Kendrick + `P×P` 2D NL 偏置 + 4,263-bit Multi-FP | **零 NIST、严格隔离训练**；与 `S20a` 组合达 Public `0.501` / **Private `0.394`**（全期第 3 高私榜！） |
| **`S20-XPhys-Fwd384`** | **自研 20-ch 跨物理正演裂解模拟模型（`S2+S3` 2-seed）** | `src/`, `scripts/` | 20 通道物理先验 + 正演谱图预测，严守 Zero-NIST 与独立底座推理 | **全期私榜冠军 (`S21 v2`, `ref 59458787`)**：在 `S20a` 上单模块因果提升 Public `+0.007` (`0.501→0.508`)、Private **`+0.009` (`0.394→0.403`，冲进 `#84–#88` / `7,276` Top `1.2%` 高位银牌！)** |
| **`S28–S33` D2 / DNX / Pure-0531** | `DreamsFP-D2` + `DreamsNX` 2-seed + `S20-Fwd384` | `scripts/` | 首次尝试 `Pure 0.531 + Standalone Downstream`；`S33b` 引入 Adaptive R1 | `S33b` Public `0.508` / **Private `0.395`**（全期第 2 高私榜！）；但 `S28b` 纯 `0.531` 锚点仅 `0.368` |
| **`S35 V12-XL` (2 seeds: `s42, s137`)** | **双向 Peak↔Atom 交叉注意力 + 物理裂解特征（大尺寸 XL）** | `scripts/s35_v12_infer.py` *(bundle)* | 严格 0-leak 全量官方 `train.parquet`（Zero-NIST），2 独立种子集成 | 在 `CLEAN_F0` 与 Wave-1/2 中是 **Block 1 前向主力**，单模稳定性极高 |
| **`S36/S37 V14-D3` (`s42`, depth-3)** | **深度 3-hop 分子图 + 双向峰-原子交互模型** | `scripts/train_s36_v14_depth3.py` | 深度 3 阶拓扑图 + 多谱输入，0-leak 训练 | `CLEAN_F0 timsTOF` 单模强手；与 `V12-XL` 组合权重 `1.15 V12 + 1.30 V14` 构成 Block 1 |
| **`S38 / S39` Dual-Encoder Bi-Retrieval** | **全库双塔检索（`BioNP-547k` 零漏召回引擎）** | `scripts/` | 547,478 天然产物数据库（COCONUT + LOTUS + NPAtlas 等 Zero-NIST 合集）±12 ppm 检索 Top-12 Novel 候选 | **Wave-2 重大发现**：`S38+S39` 共同用于 BioNP Top-12 召回（公开 NP C3 召回率 **`54.1%`**），但 R1 投票 Block 3 改用纯 `S38` (`w38=1.00`) 将基线 FP 从 `2→0` 清零 |
| **`S55 DreaMS-FT`** | DreaMS 骨干微调异构体排序器 | `scripts/train_s55_v2_clean_isomer.py` | 针对同式硬异构体做对比学习微调 | 在 `S54-T2` 8-Judge 体系中助推 Private LB 达 **`0.393`**（`0.532` 底座系最高私榜！） |
| **`S56-v2` (2 seeds: `s42, s137`)** | **跨模态 Cross-Attention 异构体判别器（Zero-ICEBERG 核心）** | `scripts/train_s55_v2_clean_isomer.py` | 严格 0-leak 跨峰-子结构交互，与 `V12/V14` 和 `S38` 三大范式正交 | **Block 2 独立支柱**；在 `S54-T2B`（带着受损底座仍拉回 `+0.006` Public）与 Wave-2（`0.537` Public / `0.382` Private）中表现极稳 |
| **上游 RAM 复用模型（`_C2_E160_STATE`）** | `ICEBERG` + `GLACIER` + `V11` + `JN4 (V10/V9/V7CP/V11)` | `scripts/build_wave2_nod2_nb.py` | 零额外 GPU 耗时（`0.0s`），严格仅覆盖 `Base-25`（对 `Novel-12` 必须显式 mask 为 `NaN` 保证线上/线下一致性） | `V11` 作为 Lane 2 独立验证器（`tims=0.6448`, `rho_v14=0.459`），`ICE+GL` 作为防乱翻 veto（`ig_drop < 0` 或 `< 1.20`） |

---

## 二、Wave 1 / Wave 2 终局架构模块（`scripts/build_wave2_nod2_nb.py`）

1. **三家族零-ICEBERG R1 议会（`L1_self3p`）**：
   - `Block 1 (Fwd)`: `1.15·V12 + 1.30·V14(s42)`
   - `Block 2 (XAt)`: `S56-v2 (s42+s137)`
   - `Block 3 (Bi)`: `S38 (w38=1.00)`
   - 仅当 `lm < tau`（`0.75` 或 `0.80`）、至少 `2/3` 家族同投 Top-1、中位优势 `bm ≥ 0.50`、最弱优势 `mm > 0.15`、无单块否决（`< 0.80`）且通过 `ICE+GL` veto 与 `NegAcid` 守卫时，才晋升 Rank-1。
2. **权威中性质量漂移救援（`L3A_Mass`）**：14-adduct 完整查表 + 基于 `lm ≥ 0.85` 无监督校准极性中位漂移 `med_off`（实测可见测试集 `pos_only = -2.31 ppm, dual = -1.69 ppm`），仅在极性已校准且 `|ppm0 - ctr| > 9.5 ppm` 而 `|ppm_j - ctr| ≤ 5.0 ppm` 时三家族一致救援（未校准极性 fail-closed 收紧至 `15.0/7.0 ppm`）。
3. **RAM 零耗时 `V11` 校验通道（`L2_V11`）**：在 `Base-25` 内 `Fwd + S56 + V11 + Bi` 共识且严格 `b_ig[0] - b_ig[j] < 0`。
4. **全 5 范式高余弦覆盖通道（`L3B_All5`）**：在 `lm ≥ tau` 区域要求 `Fwd + S56 + S38 + JN4` 全票一致且 `b_ig[0] - b_ig[j] < 0`（含 RAM 预过滤，仅约 5% 分子进入 GPU 队列）。**终榜验证：`P3 SafePlus (L3B=OFF)` Private `0.382` 略胜 `P4 Full / P2 TightFull (L3B=ON)` Private `0.381`**，证实了终局与 `cdx` 联手选择关闭 `L3B` 的判断！
5. **物理去质子位点守卫（`NegAcid`）**：在 `neg_only` 下禁止 `acid ≥ 1 → acid == 0` 换位（`8:1` 贝叶斯因子）。
6. **受控 `MASS-TOP8` + `R2-Swap (KEEP1)`**：严格锁定 Rank-1，在 `lm` 全区间对 Ranks 2–25 做质量带稳态分区与高共识 Rank-2 提拔（`CLEAN_F0` `12W/0L`）。
7. **5 项 `cdx (xhigh)` 安全加固（Round 2 独有）**：严格 `Base-25` 空间 `argmax(:nb)` 与标准化、`nanargmax` 全 NaN 守卫、`lm` 有限值守卫、`L1` 共同有限支撑、非补偿性 `v12>0 & v14>0` 与 `ice/gl` 逐个否决。

---

## 三、已证伪 / 永久封杀清单（Anti-Patterns — 以后切忌重复踩坑！）

| 被证伪方向 | 精确证据与失败原因 | 对应记录 |
|---|---|---|
| **过度锚定 Public `0.531/0.532` 公共 Notebook** | 公共 `0.532` 锚点 Private 暴跌至 **`0.370`**（`-0.162` 震荡！），而我方早期独立管道 `S21 v2` 达 **`0.403`**、激进破壳版 `S54-T2` 达 **`0.393`**。Public LB 仅 ~125 分子，堆叠公共脚本的边际启发式是全赛事最大陷阱。 | `archive/POSTMORTEM_PUBLIC_VS_PRIVATE.md` |
| **MaxEnt 综合分选模 & `TruthPop0` 单边背书** | MaxEnt 重加权将 `ESS` 压至 `20.91`，导致 4 个面板全部与 LB 反相（`tau_b = -0.13 ~ -0.32`）；必须用未加权多面板 + 骨架聚类自助法。 | `history/docs/strategic_memory_20261206.md` |
| **`V14 2-seed RRF`** | LOO 消融净跌 **`-0.0028`**（`-4 TP / +1 FP`，4/5 折输）：`1/(4+rank)` 毁掉了 `MAD-z` 连续幅度差距。 | `history/wave2_debates/` |
| **`DreamsFP-D2` 塞进 R1 议会（Wave 2）** | 线下 `CLEAN_F0 timsTOF` 实测 `-0.0107`（与 `0.532` 分布冲突）。 | `archive/audits/wave2_nod2_strict_stack_audit.json` |
| **`FIORA-OS` / `Cold-Decoy` 全系列** | 协变量硬编码 `"instrument": "HCD"`、`6.23s/mol` 过慢，公榜 `0.526→0.521→0.510→0.503` 三连跌。 | `history/docs/strategic_memory_20261206.md` |
| **Stage 3A 后置纯物理快筛 5 臂** | `magma_v2_cal / tfidf / isotope_m1m2 / multi_adduct_ppm / bpi_acidbase` 在 `4,120` 分子上 ΔMRR 仅 `-0.00011..+0.00012`，全军覆没。 | `history/docs/strategic_memory_20261206.md` |
| **第三方未验证高分权重（`zjzdgrzh V14/V18`、`d3-full`）** | 双零泄漏 `ENP-48` 上融合反跌 `-0.0144`（`0.6037→0.5893`），且来源/泄漏不可审计。 | `history/artifacts/casmi26_wave2_breakthrough_plan_20261214.md` |
| **SMARTS 一步生物转化 & BioNP 扩 `k=12→50`** | `SMARTS` 救回 `0/181` C4；`k=12→50` 全集仅多覆盖 `7/1,331`（timsTOF 仅 `1/288`）。 | `history/artifacts/casmi26_wave2_breakthrough_plan_20261214.md` |
| **事后拟合残差规则（`P4+`、`M5b`、`M6`、`RejR1`）** | `cdx (xhigh)` 审计证伪：小样本残差过拟合（二项 FP 上界 28%），`RejR1` 盲翻 61 次换 `0` timsTOF TP。 | `history/wave2_debates/cdx_spectral_p4plus_reply.md` |
| **非 fold-safe `Soft-Tversky` & `Rank-Only Fusion`** | `Soft-Tversky` 假增益来自泄漏 checkpoint，合法 `f0` 全负；Rank-Only 融合在 NP250 暴跌 `-0.0374`。 | `history/docs/strategic_memory_20261206.md` |
