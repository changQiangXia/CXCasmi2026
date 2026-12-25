# Top Competitors' Solutions Synthesis — Enveda CASMI 2026 (19 Verbatim Gold & Silver Write-ups)

本文基于官方 Kaggle API 逐字抓取的 **19 篇顶级方案原文**（涵盖 **#1–#24 全部已公开发表的金牌方案** + **#33/#36/#40/#42/#61/#74 关键银牌震荡与从头生成报告**，完整原文保存于 [`raw/`](raw/)，逐队拆解笔记见 [`notes/`](notes/)），系统提炼出 CASMI 2026 的终极胜负手，并与我方 50 发完整轨迹做逐维度深度对照。

---

## 一、全赛事大盘与惊天震荡全景

- **赛事规模**：**7,425 支队伍、262,000+ 次提交**（AI Coding Agent 全面参战的历史级现象：#1、#2、#11、#12 等多支顶队均公开声明几乎 100% 由 AI Agent 编写源码，人类专注架构、物理诊断与反过拟合纪律）。
- **测试集真相**：隐藏测试集仅 **`400` 个 timsTOF 天然产物分子**，其中 **Public LB = `125` 分子 (`31.25%`)，Private LB = `275` 分子 (`68.75%`)**。单个分子 Rank-1 翻转即可撬动 Public LB **`±0.008`**（R2↔R1 = `±0.004`）。
- **史上最剧烈公共脚本大崩盘**：
  - 超过 1,000 支队伍复刻或微调的公共 `0.531–0.532` Notebook 锚点，在 Private LB 暴跌 `-0.162` 至 **`0.370`**（仅排名 **`#1,200–#1,975`**！）；
  - Public Top-50 中最终仅 **6 队**保住金牌；Private Top-24 的 **Public 排名中位数约为 `#1,000`**（#1 MarvinTMB 从 `#2,452 → #1`，#11 ShunkiKyoya 从 `#4,528 → #11`！）；
  - 在 `≥ 0.50` Public 的 3,200+ 支队伍中，公私榜相关系数仅 `r = 0.33`；而在纯自研变体内部（#16、#61），公私榜甚至呈**负相关 (`Spearman = -0.18 ~ -0.57`)**，而零泄漏本地 CV 与 Private LB 相关高达 **`+0.87 ~ +0.962`**！

---

## 二、Top 19 方案全景总表

| Rank | Team | Public LB | **Private LB** | 未选更高 Private | 核心技术范式 | 单篇笔记 / 开源代码 |
|---:|---|---:|---:|---:|---|---|
| **#1** | **MarvinTMB** | *(Rank #2452)* | **`0.509`** | — | 零公共脚本/零启发式/零流行度；第一性原理拆瓶颈 + 5 物理引擎 + de novo | [Note](notes/rank01_MarvinTMB.md) · [GitHub](https://github.com/CarsonBurke/casmi) |
| **#2** | **Ignis in Specu** | `0.551` *(弃 `0.569`!)* | **`0.486`** | `0.489` *(e2e)* | 重训 GLACIER 合成 **29M 谱/6M 分子** + FPNet(31.5M) + **4× `Qwen3.5-0.8B` 端到端 Spec→SMILES**（C3 实证 `0.069`） | [Note](notes/rank02_Ignis_in_Specu.md) · [GitHub](https://github.com/kllee0723/enveda-CASMI26-molecule-id-mass-spectra) |
| **#3** | **Camaro** | `0.559` | **`0.473`** | `0.479` *(100% 80ch)* | `+1e` 电子质量校正 + `106M` PubChem 级联 + **MARASON 检索增强 MS2** + 9× GrAFF-MS + **80ch 多指纹成对注意力** + 碎片重组 C3 | [Note](notes/rank03_Camaro.md) |
| **#4** | **Jensen's mole(cule)s** | `0.526` | **`0.465`** | `0.476` *(保守融合)* | 7 家族×5 折 + **DB/Gen 门控排序** + **4 双向 Transformer (P2S+S2P)** + 方差保持重标定 + 1.5M FIORA 合成谱 | [Note](notes/rank04_Jensens_molecules.md) · [GitHub](https://github.com/keithtyser/enveda-casmi-2026) |
| **#6** | **Kamil Machalica** | `0.475` | **`0.455`** | **`0.483`** *(S109 单池!)* | 零第三方权重；RTE + **双 Writer (`FP4 + WR1 类似物引导`)** + 正向碎片 + **三逆向净谱支持 Judge (`log P_spec - log P_formula`)** | [Note](notes/rank06_Kamil_Machalica.md) · [GitHub](https://github.com/machalx/casmi26-reproduction) |
| **#8** | **DrHB** | `0.506` | **`0.453`** | — | 91M 纯化学预训练生成器 + **`PathDAG/PathFlow` 马尔可夫裂解 DAG** + **`SpecSet` 候选×峰轴向精排**（单 T4 `7.5h`） | [Note](notes/rank08_DrHB.md) · [GitHub](https://github.com/DrHB/casmi26-8th-place-solution) |
| **#11** | **ShunkiKyoya** | `0.427` *(#4528)* | **`0.448`** | — | 零流行度/零启发式；**Set Transformer 多谱 FPNet + 自训 GLACIER 合成谱** + 人类–LLM 交替简化 | [Note](notes/rank11_ShunkiKyoya.md) · [GitHub](https://github.com/ShunkiKyoyaP0/casmi2026_11th_solution) |
| **#12** | **deanodotdotdot** | `0.510` | **`0.447`** | `0.449` | `90.5M` 索引 + **9.8M 正/负 timsTOF GLACIER 合成谱** + 9 家族（`FLARE ColBERT 99.9M` / `F7-AnaCross` / `FIORA-G3` / **`RingExo-416`**） | [Note](notes/rank12_deanodotdotdot.md) · [GitHub](https://github.com/deanodotdotdot/casmi-2026) |
| **#16** | **24/365** | `0.541` | **`0.440`** | `0.458` *(纯 GORA)* | 双独立栈 (`GORA` + 重建 `APRIO`)；`93M` PubChem + **二轮类似物编辑生成 (`57.4%` C3 Recall@25)**；CV-Priv `r=0.87` | [Note](notes/rank16_24_365.md) |
| **#18** | **赞美愚者** | `0.443` | **`0.438`** | — | 100% 从零训练；5 正向家族 + **`XENC-M` (`0.17M`) 峰级轴向精排** + 封杀 `Enveda-180` 捷径 + 拆 `s*≥0.8` 门控 | [Note](notes/rank18_ZanMeiYuZhe.md) · [GitHub](https://github.com/chronoscop/Enveda-CASMI-2026) |
| **#19** | **aleksandr3312** | `0.460` | **`0.437`** | — | 纯检索三图网络家族：**`PhysKAN` 正向碎片图 Transformer** + 直接交叉注意力 + 逐原子对齐关联分子 GNN | [Note](notes/rank19_23_24_Gold_Summary.md) · [GitHub](https://github.com/algapchenko/casmi26-sysv3) |
| **#23** | **N** | `0.488` | **`0.433`** | `0.442` *(comb3)* | 四池检索 (`97.6M`) + 自训 FPNet/GLACIER/Rank25 + **`P3` 三生成器插 R2–5 (C3 Recall `23.8%→55.7%`)** + `H1` R1 护盾 | [Note](notes/rank19_23_24_Gold_Summary.md) |
| **#24** | **CHU1PC** | `0.543` | **`0.433`** | `0.444` *(v12.1)* | 严格化学家族隔离 (`Tanimoto≥0.7` & 同骨架双禁) + `6×` Logit 校准 (`+0.066`) + FP32 精排 + 证明 125 分子公榜假零效应 | [Note](notes/rank19_23_24_Gold_Summary.md) |
| **#33** | **Oikantik Basu** | `0.561` | **`0.421`** | `0.438` *(Gold!)* | 同式扩池 `25→250`（召回占总增益 75%）+ 图碎片正向 + 32-state 异构体精排 | [Note](notes/silver_shakeup_and_denovo_highlights.md) |
| **#36** | **O. Parfionov** | `0.555` | **`0.420`** | `0.440` *(Gold #16!)* | 270 发震荡实证（公共融合均值掉 `0.116` vs 自研仅掉 `0.053`）；40% 模拟谱对比检索 + ICEBERG/GLACIER | [Note](notes/silver_shakeup_and_denovo_highlights.md) |
| **#40** | **Deniz Özaydın** | `0.507` | **`0.418`** | `0.442` *(Gold #16!)* | `8.9M` 模拟谱逆向 + **`Look-Again V1_11` 二次读谱架构**（修 200× 损失尺度失衡后 Private `+0.020`） | [Note](notes/silver_shakeup_and_denovo_highlights.md) |
| **#42** | **istinetz** | — | *(42nd)* | — | **3D 质量差 MPNN + `1,024` 分子子图 BPE 从头组装**（零查库新 NP 达 `0.293 MRR / 63.7% Top-25`） | [Note](notes/silver_shakeup_and_denovo_highlights.md) |
| **#61** | **Mater Tow** | *(#165)* | **`0.411`** | `0.418` | 790 分子 9 来源本地 CV 与 Private 相关 **`+0.962`** vs Public **`-0.572`**；公共 `v214` R1 掉 `-0.185` | [Note](notes/silver_shakeup_and_denovo_highlights.md) |
| **#74** | **Hawksartelier** | `0.510` | **`0.406`** | — | 揭示 PubChem Top-25 有 **`52.5%` 立体/互变异构重复**；2 步断裂+20 重排正向 + 75 骨架模型 | [Note](notes/silver_shakeup_and_denovo_highlights.md) |
| — | **我方最高自研 (`S21 v2`)** | `0.508` | **`0.403`** *(未选, ~#85)* | — | 独立 `S20a + 2×S20-XPhys-Fwd384` (20ch Zero-NIST)，未锚定 `0.532` | [Postmortem](../archive/POSTMORTEM_PUBLIC_VS_PRIVATE.md) |
| — | **我方终选 (`Wave 2`)** | **`0.537`** | **`0.381–0.382`** *(#372)* | `0.393` *(`S54-T2`)* | 纯 `0.532` 底座 + Zero-Leak 3P R1 + L3A/L2/MT8/R2-Swap (`P3 SafePlus 0.382 > P4/P2 0.381 > 0.532 0.370`) | [Postmortem](../archive/POSTMORTEM_PUBLIC_VS_PRIVATE.md) |

---

## 三、金牌军团（`0.44–0.51`）共性的六大决胜支柱

跨 19 篇顶级方案，凡是稳定突破 **`0.44+` Private** 的队伍，几乎全部同时命中以下 **6 大共性支柱**：

### 支柱 1：大规模「自训正向模拟器 → 千万级合成谱 → 反哺逆向/生成模型」的数据飞轮
- **最震撼的共同规律（The Bitter Lesson）**：真实训练库只有 ~27 万个分子（且严重偏向常见合成物与 Orbitrap/QTOF），而测试集是罕见/全新天然产物。
- **#2 Ignis** 重训 GLACIER 模拟 **2,900 万条谱图覆盖 600 万结构**；**#12 deanodotdotdot** 模拟 **980 万条正/负 timsTOF 谱**（第一波 326 万模拟谱单步暴涨 **`+0.084` Public**！）；**#40 Deniz** 用 **890 万合成谱**；**#4 Jensen** 用 **150 万 FIORA 合成谱**；**#11 ShunkiKyoya**、**#16 24/365**、**#36 Oleksandr**（40% 模拟谱把未见 NP 检索从 `0.416 → 0.519`）全部跑通了这条正反双向飞轮！
- **我方差距**：我们一直只在官方 `2.54M` 真实谱上训练，**从未构建千万级 COCONUT/NP-like 合成谱反哺飞轮**——这是我们与 `0.45+` 金牌区之间最大的模型容量/数据覆盖鸿沟。

### 支柱 2：真正覆盖 Class 3（全库不存在的全新天然产物）的生成与重组机制
- **#2 Ignis** 用线上"全库归零"探针铁证：全库不存在的 Class-3 分子仅靠生成模型就稳拿 **`0.069` Public & `0.069` Private**！
- 金牌区覆盖了三条成功路线：
  1. **端到端 Spectrum→Formula→SMILES 语言模型**（#2 `Qwen3.5-0.8B`、#4 4×双向 Transformer、#6 `FP4+WR1` 类似物引导 Writer）；
  2. **类似物种子驱动的化学编辑 + BRICS/碎片切割重组**（#3 冻结原分插 +20 重组候选、#12 `1.11M NP × 277 生物反应`、#16 二轮生成达 `57.4%` C3 Recall@25、#23 三生成器插 R2–5 把 C3 Recall 从 `23.8% → 55.7%`）；
  3. **3D 质量差 MPNN + 子图 BPE 组装**（#42 零查库新 NP 达 `63.7%` Top-25）。
- **我方差距**：我们的 `BioNP-547k` 只能覆盖"在公开天然产物库里但不在 `0.532` Top-25 里"的分子（对全库不存在的真正 Class-3 覆盖为 `0%`）；而后期在 `Wave 2` 中又因为 Public LB 压力改成了严格 `Base-25 + R1-only`，甚至放弃了 `S54-T2` 在 `R2–25` 吃到的 `BioNP 37→25` 红利（直接丢掉 `0.393 → 0.382` 的 `-0.011` Private）。

### 支柱 3：突破 Top-25 牢笼的全 PubChem (`90M–106M`) 召回 + 精确化学键去重
- **#3 (`106M`)、#12 (`90.5M`)、#16 (`93M`)、#23 (`97.6M`)、#40 (`92.9M`)、#74 (`105M`)** 全部构建了近亿级精确质量索引，再经轻量检索器/正向模型收窄到 100–500 候选精排（#33 证明扩池召回贡献总增益的 **75%**！）。
- **RDKit 关键细节（#4、#24、#33、#74 多队独立发现）**：必须**先去立体化学 (`RemoveStereochemistry`)，再规范互变异构体 (`TautomerEnumerator`)**，再取 InChIKey-14！PubChem Top-25 原始列表里高达 **52.5% 是立体/互变异构重复**，顺序反了还会错掉 `0.52%` 的天然产物键。

### 支柱 4：精细到「单峰 / 裂解 DAG / 成对异构体对比」的新一代精排架构
- 传统全局指纹相似度在同式近异构体上天然模糊（#18 指出 `94%` 库内失误是同式异构体；#12 用 29,000 对近异构体证明真正区分异构体的是 `m/z ≥ 150, 强度 ≥ 5%` 的排他性强峰的有无！）。
- 金牌区由此演化出四大精排利器：
  1. **候选 × 峰 二维轴向注意力**（#8 `SpecSet` 显式惩罚"预测有峰但实测无峰"，单步 Private **`+0.077`**！#18 `XENC-M` 在真菌 NP 涨 `+0.0357`）；
  2. **80ch 多指纹候选对相似度注意力**（#3 Camaro，`0.472 → 0.479` Private）；
  3. **ColBERT 双向 Peak↔Atom MaxSim + 关联参考谱交叉注意力**（#12 `FLARE 99.9M` + `F7-AnaCross` 盲孪生校准；#3 `MARASON` 检索增强 MS2；#19 逐原子对齐关联分子 GNN）；
  4. **逆向净谱图支持度 & 双向 P2S/S2P**（#6 `log P(SMILES|spec) - log P(SMILES|formula)`；#4 双向 Transformer + 自提案掩码）。
- **特别加分项**：#12 原生负离子 GLACIER + 专打 `[M+Na]+/[M+K]+` 的 `RingExo-416` 终局日单步 `+0.010–0.012` Private；#3 正离子 timsTOF `+1e` (`+0.00054858 Da`) 校正 `+0.003–0.004`。

### 支柱 5：彻底脱离 `0.531/0.532` 公共栈、杜绝公榜过拟合与 `Enveda-180` 捷径
- **铁律一致性高达 100%**：#1、#2、#3、#4、#6、#8、#11、#12、#16、#18、#19、#23、#24、#36、#40 **全员印证**：凡是耦合或依赖公共 `0.531/0.532` 栈的提交，Public 再高（`0.547–0.569`），Private 全线惨跌 `0.06–0.17`！
- **隐形捷径警报**：#18 和 #24 独立抓出 `Enveda-180` 合成物占训练集 timsTOF 权重极高（高达 93%），喂入仪器/CE 标签会让模型学出 `AUC 0.994` 的捷径并在真实 timsTOF 天然产物上反伤！丢掉仪器标签 + 降权 `Enveda-180` + 做打乱谱安慰剂校验是标准解法。

### 支柱 6：抗公榜诱惑的「双终选多样化纪律」
- 几乎所有痛失更高名次的强队（#4 丢 `-0.011`、#6 选了 98.1% 重合的两发丢 **`-0.028`**、#16 丢 `-0.018`、#23 丢 `-0.009`、#24 丢 `-0.011`、#33 丢 `-0.017`、#36 丢 **`-0.020`**、#40 丢 **`-0.024`**，以及**我方丢 `-0.022` (`0.403 → 0.381`)**！）都死在同一个原因：**被 125 分子 Public LB 的短期高分（`+0.002 ~ +0.030`）吓退，放弃了本地 CV 最强、最独立、重合度最低的纯自研方案！**
- 相反，**#2 Ignis** 狠心弃掉 Public `0.569`（Private `0.427`）改选 `0.551` 纯自研 `e2e`，直接保住亚军（`0.486`）——堪称全赛事最经典的终选决策范本。
