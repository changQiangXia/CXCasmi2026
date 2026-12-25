# Enveda CASMI 2026 — Master Improvement Plan v2

> **制定日期**：2026-12-03（距报名/组队截止 4 天，距最终提交截止 11 天）  
> **方法论底座**：`kaggle-score-climb`（264 场案例 + 364 条 GM 断言 + `lb_noise.py` + `plan_tracker.py`）× `agentic-kaggle-skill` × `nvidia-kaggle-skill`  
> **治理架构**：三层双审体系——用户（最高统筹/审批提交） → Antigravity Gemini（研究主管/独立审计） → Codex `deepseek-flash` 主会话 `01a237e4-583d-7fe2-8945-41d73815ab87`（执行位，禁止升级 CLI，禁止未经批准提交）  
> **预注册台账**：[plan_tracker_v2.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/plan_tracker_v2.json) ｜ **工作区同步副本**：[improvement_plan_v2.md](file:///root/autodl-tmp/enveda-casmi-2026/docs/improvement_plan_v2.md)

---

## 1. 事实底座（Competition Card & 诊断）

### 1.1 赛事与评测硬约束（证据等级：官方）

| 维度 | 核实事实 |
| --- | --- |
| **竞赛** | `enveda-CASMI26-molecule-id-mass-spectra`（Featured Code Competition，总奖金 \$50,000，冠军 \$16,000，6,629 队） |
| **任务与指标** | 为每个未知分子从 1–16 条 timsTOF LC-MS/MS 谱图输出最多 25 个有序 SMILES，指标为 **MRR@25**（仅首个命中计 `1/rank`，Rank-1=1.0、Rank-2=0.5、Rank-3=0.333，**Rank-1 vs 2 单步价值 0.500**） |
| **结构匹配口径** | 锁定 **RDKit 2026.03.3**：`RemoveStereo → TautomerCanonicalize → InChIKey[:14]`。注意：`train.parquet` 自带 `inchikey14` 列与官方 metric key 存在约 **1.6%（4,467 条）错位**（[gemini 1.md](file:///root/autodl-tmp/documents/gemini%201.md) / `#762746`） |
| **数据规模** | `train.parquet`：2,539,608 条谱、275,810 唯一存储 InChIKey14（274,195 官方 scorer key）、11 个谱库（含 1,153,785 条合成小分子 `enveda-180` + 250 分子 1,184 谱 `enveda-np-examples` timsTOF 天然产物）。隐藏测试集：约 400 个互不相同天然产物/类天然产物分子（约 1,500–2,500 谱，10 种加合态、正负双离子模式），Public/Private ≈ **31% / 69%**（约 **124 / 276 分子**） |
| **测试三类新颖度** | Class 1（有公开参考谱）、Class 2（在 PubChem/COCONUT 中无公开谱）、Class 3（不在 PubChem 的新结构）；比例隐藏 |
| **平台约束** | 纯 Notebook 提交，**离线无网**，CPU/GPU 均 **≤ 9 小时**；每日 5 次提交；最终选 **2 个提交**；**Entry/Merger 截止 2026-12-07 23:59 UTC**（务必确认已接受规则！），**最终截止 2026-12-14 23:59 UTC** |
| **合规红线** | `#750330`（官方）：允许开源含非商用（CC-BY-NC）数据；**严禁 NIST 数据及其衍生模型权重**（包括原版基于 NIST'17 训练的 FIORA 权重！）。`#764288`（2026-12-02）：社区已向主办方质询 4 个热门第三方数据集的溯源可复现性（详见 §5） |

### 1.2 实时榜单与 Public LB 噪声精算（2026-12-03 实测）

| 榜位 | 队伍 / 来源 | Public MRR@25 | 与我们当前 `0.517` 差距 | 备注 |
| --- | --- | ---: | ---: | --- |
| `#1` | `pjmathematician` | **0.573** | `+0.056` | 榜首 |
| `#2` | `Shehab Alshehabi` | **0.570** | `+0.053` | — |
| `#3` | `Legends` | **0.557** | `+0.040` | — |
| `#10` | `trust CV !!` | **0.541** | `+0.024` | 前十线 |
| `#20–22`（金牌线） | `snehal` / 金牌边界 | **0.533–0.536** | **`+0.016~+0.019`** | 较旧文档 0.529 已上移 |
| `#151`（公开天花板） | `kozykappa` / `ozertuu`（12-03 验证） | **0.520** | `+0.003` | 152 队扎堆 0.520 |
| **我方当前锚点** | `59271557`（exact 0.517 baseline） | **0.517** | `0.000` | 今日 5 次额度已用完；C1/C2 均未提交且已证实零增益 |

用 `kaggle-score-climb/scripts/lb_noise.py` 对 `n_test=400, public=31% (n=124), private=276, sd=0.44` 精确测算：
- **Public LB SE ≈ `0.03951`**（95% 区间 `±0.07745`），Private LB SE ≈ `0.02648`；
- 相关系数 $\rho=0.96$ 时，**95% 双侧最小可检测提升 MDL = `0.01468`**（跨家族 $\rho=0.95$ 时 **MDL = `0.01642`**）；
- 观察到 `+0.005` 的公榜领先时，**私榜反转概率高达 `25.2%`**（与 `#762779` 独立重采样实测 `+0.005` 纯噪声出现率 `45.3%` 一致）。

> [!IMPORTANT]
> **战略结论 1**：在 124 分子的 Public LB 上，任何 `< +0.010` 的局部微调在统计学上完全不可分辨，且极易引发私榜回撤。要突破 `0.520` 扎堆区并冲击 **`0.536+` 金牌区**，必须放弃单旋钮微调，转向 **预期单步增益 `≥ +0.010` 的结构性重构与正交新信号**。

---

## 2. 公开区深度差分审计（2026-12-03 实时情报 + 源码级审计）

我们通过 `nvidia-kaggle-skill` 拉取了截至 **2026-12-03** 的最新高分公开核（SDK 核验真实计分）与讨论区（`discussions.db`），并由 Codex（[wo01b_report.md](file:///root/.gemini/antigravity/brain/5c4328df-783b-442c-9c22-63ae8aeb4199/scratch/wo01b_report.md)）完成本地 9 个公开 notebook 的逐 cell 差分。

### 2.1 实时公开核真实计分核验（杜绝被标题误导）

| Public Kernel | 标题宣称 | **SDK 核验实得** | 核心增量与真相 |
| --- | --- | ---: | --- |
| `ozertuu/casmi26-0-517-from-peaks-to-structures` | 0.517+ | **0.520** | V66AG + ExtLib2 GNPS + FR 3-25 + APRIOR/UNIQ/NPX/NPF/E180X + VT + ICEBERG/GLACIER |
| `kozykappa/casmi26-lb-0-520-v66ag-overlay-ice-gl` | 0.520 | **0.520** | 精确 `0.517` 后追加两步：① `formula_consensus` 文档热度 overlay；② 受保护 ICE+GL（`#764460`） |
| `kozykappa/casmi26-lb-0-520-v66ag-nlc-overlay-ice-gl` | 0.520 | **0.520** | 加 NLC 无变化（实证 NLC 为中性） |
| `dennis6886/casmi26-parent-spectrum-reranking` | 0.517 | **0.517** | 我方唯一已计分锚点；但在 `alexchilton` 账户上因 wall-clock 丢后期阶段两次掉到 `0.497` |
| `alexchilton/casmi26-0-520-what-moved-the-board-78-arms` | 0.520 | **0.514**（页面） / `0.520`（其 59278264 提交） | **215 次提交 / 78 个单旋钮消融铁证**：仅 5/78 增益 `>+0.002`，27 平，**42 跌**（最惨 `-0.047`）；每次真正涨分都来自**正交新信号** |
| `dfenglei/casmi26-p520-fork` / `josepedrosolano/casmi26-p518ag` | 0.520 / 0.518 | **0.503 / 0.496** | 标题虚高，实测均大幅低于 0.517 |

### 2.2 源码级挖出的 `0.520` 五大结构性漏洞（我们的核心超车口！）

通过直接审阅 `kozykappa_0520`（Cell 35–36）与 `ozertuu_0520`（Cells 12–34）源码，我们发现了公开区 **152 支 0.520 队伍全部共有的 5 个硬伤**：

1. **【漏洞 1 — 数学 Bug】2-isomer 同分子式组在 ICE+GL 中永远平局、零交换！**
   - `kozykappa_0520` Cell 36 与 `#764460` 明确使用 `score = z(rank) + 0.5*z(ICEBERG) + 0.5*z(GLACIER)`。
   - 对任意只有 2 个同分子式异构体的组（实际最常见情形！），z-score 必为 `(+1, -1)`；即便 ICEBERG 与 GLACIER 一致强烈支持第 2 名，总分也是 `(+1, -1) + 0.5*(-1, +1) + 0.5*(-1, +1) = (0, 0)` —— **严格平局，stable sort 永远保留原序**！这意味着正演模拟在所有 2-异构体组中完全失能。
2. **【漏洞 2 — 高私榜 Shakeup 陷阱】`0.517 → 0.520` 的 Overlay（Cell 35）完全不看质谱！**
   - `evidence_order` 源码：`signal = 0.75*mass_score + 0.50*consensus + 1.10*docs`，纯粹靠 PubMed 引用数、LOTUS 天然产物条目、PubChem 热度重排，甚至把 Rank 2–4 提为 Rank-1，**MS/MS 谱图输入权重为 0**！这在热门已知天然产物上能蹭 `+0.003` 公榜，但在新/冷门天然产物上存在严重私榜回撤风险（呼应 `arXiv:2611.28096` 先验作弊警告）。
3. **【漏洞 3 — 14 层串行覆写 + 中途截断丢真值 + 锁死 Rank 1–2】**
   - `ozertuu_0520` 由 **14 个独立串行启发式规则**逐层覆盖（`v8 mass → N-1c → N-1c D-L1 → Dual-Mode Sync → ExtLib2 → P5 → FR 3-25 → APRIOR → UNIQ → NPX → NPF → E180X → VT → Overlay → ICE+GL`）：
     - 中途多次截断 25 导致真值被提前踢出（我们此前审计已证实 `submission_before_agree` 直接丢掉 8/12 真值）；
     - 训练得极干净的物理碎片图模型 **`fr_model.pt`**（5 层 GINE + 2 层 Peak Transformer，`val_masked_leak=0`，验证 MRR `0.88919`）被硬锁在 Ranks 3–25，**完全不准参与占 MRR 权重 50% 的 Rank 1 vs 2 决策**；
     - `spectra_chemistry` 物理碎片表（**`structural_intensity` 对同式异构体真假 AUC = `0.75686`**，零预训练泄露！）在 `0.517`/`0.520` 中**完全未被直接使用**。
4. **【漏洞 4 — 负离子模式盲区 + 算力错配】**
   - Cell 36 显示 **GLACIER 仅接收 `[M+H]+`（及少量正离子代理）**，测试集中所有负离子（`[M-H]-`、`[M+FA-H]-`）与 `[M+Na]+` 分子完全没有 GLACIER 正演信号；
   - 同时，已近饱和的 Class 1 直检分子（MRR `0.980`）仍在消耗正演与后期算力，导致难例只能扫 Top-25 且频繁触发 wall-clock 丢阶段（`dennis6886` 两次掉 `0.497`）。
5. **【漏洞 5 — 仍停留在旧 BCE FPNet，缺失 DreaMS / Contrastive-Listwise 跨模态通道】**
   - `0.520` 仍全部依赖旧 BCE 训练的 FPNet（`v3/v4b/v80`）。`arXiv:2602.16507` 证明指纹 BCE 与检索 MRR/HR@1 存在目标冲突，而 **DreaMS + MSAlign 轻量对比/Listwise 对齐头**（`arXiv:2605.19752`）尚未进入任何主流公开 0.520 管线——且 **115.4 万条 Enveda180 DreaMS embeddings（4.73 GB）和 386 MB 模型权重已经躺在我们的本地磁盘上！**

---

## 3. 本地资产、算力与磁盘硬审计

基于 Codex [wo01_report.md](file:///root/.gemini/antigravity/brain/5c4328df-783b-442c-9c22-63ae8aeb4199/scratch/wo01_report.md) 与 [wo01b_report.md](file:///root/.gemini/antigravity/brain/5c4328df-783b-442c-9c22-63ae8aeb4199/scratch/wo01b_report.md) 及独立核查：

### 3.1 核心可用资产一览

| 资产类别 | 精确路径与规格 | 就绪度与复用约束 |
| --- | --- | --- |
| **结构/骨架互斥 5 折** | [structure_folds.parquet](file:///root/autodl-tmp/enveda-casmi-2026/splits/structure_folds.parquet)（275,810 stored key）+ 外部 `casmi26-identity-disjoint-validation-folds`（274,195 scorer key，含 4,364 个 alias 归一 + 11 library / 83 instrument / 5 analogue folds） | **高**：优先采用外部 scorer-key 对齐版并叠加 MassSpecGym 排除掩码 |
| **MassSpecGym 重叠排除表** | `hengck23-dreams-enveda-casmi26/MassSpecGym_DreaMS_meta.pkl`（231,104 行，**28,929 个唯一 InChIKey**） | **高**：可直接抽取 28,929 结构作预训练泄露代理掩码（注：ICE/GL 无独立 manifest，须注明代理边界） |
| **DreaMS 预计算嵌入与权重** | `Enveda180_DreaMS_embeddings.npy` `(1153785, 1024)` float32（4.73 GB）+ `MassSpecGym_DreaMS_embeddings.npy` `(231104, 1024)` + `embedding_model_state_dict.pt`（386 MB） | **极高**：无需重算 115 万条谱图嵌入，RTX 4080 32 GB 上可直接拉大 InfoNCE batch size（配合 386 GB RAM 零 IO 瓶颈），训 MSAlign 对齐头约 3–5h |
| **物理碎片图模型 & 化学表** | `taeyangg4-casmi26-fr3to25-clean/fr_model.pt`（768k 参数，5L GINE + 2L Peak Transformer，`val_masked_leak=0`，MRR `0.88919`，训 53 min / 1.9 GB VRAM）+ `spectra_chemistry/*.csv`（`structural_intensity` AUC `0.75686`） | **极高**：零预训练泄露，训练极廉价，但当前 `0.517/0.520` 未充分使用 |
| **模拟 Ranker 训练行** | `sim_rank_rows_nofp.npz` `(399790, 51)` + `fp16k/fppair` `(399790, 39)`（4,500 query groups，含 `S∈{Class-1, Class-2}` 与 7 个 query set）；`rank_train.npz` `(142762, 31)`（819 groups） | **中高**：可用于冷启动/对比，但无原始 `molecule_id` 且在 `#764288` 溯源清单中；**自建端到端 OOF 表才是主训练源** |
| **正演与检索底座** | `ICEBERG 2.1`、`GLACIER`、`FPNet`（含 leak-free / fold-safe）、`VT 47.7M`、`PubChem 105.9M`、`ExtLib GNPS`、`catalogue_replay_checkpoint`（120×25） | **全齐**：`oof/` 与 `models/` 当前为空，亟需先跑出自己的 clean OOF 账本 |

### 3.2 算力与磁盘现状（已按 2026-12-03 20:10 升级硬件更新）

- **本地算力**：**NVIDIA RTX 4080（32 GB 显存，可用 32.2 GB，0% 占用）+ 12 核 CPU + 386 GB 可用内存**。
  - **显存红利（+8 GB VRAM）**：InfoNCE/Listwise 对比学习（H3）与大分子图 GNN（H4）可将 batch size 放大 1.5–2×，CatBoost QuerySoftMax 与 SetMLP 可全程 GPU 加速；单步算力较 4090 略慢约 15–25%，已同步微调训练耗时预估。
  - **CPU 并发规范**：由 16 核调整为 **12 核**，所有多进程脚本（RDKit、LightGBM CPU、Numba、DataLoader）统一锁定线程上限 `nproc=12`，重计算优先走 32 GB GPU + 386 GB RAM 缓存。
- **本地磁盘（紧箍咒已解除！）**：`/root/autodl-tmp` 已扩容至 **150 GB**（已用 38 GB，**可用 113 GB**；系统盘 `/` 另剩 12 GB）。
  - **研发红利**：本地可以完整持久化 **全 5 折结构互斥 OOF + 完整 Top-100 多通道特征表 + 多模型家族检查点**，让 H2（Meta-Reranker）与 H6（Rank-Matching 融合）支持秒级回溯对比，不必再为 13 GB 上限被迫删缓存或压缩特征；但上传 Kaggle 推理仍保持 **Producer / Consumer** 架构，保持单个私有 Dataset 紧凑清晰。
- **Kaggle 9 小时运行预算**：`frozen_0465` 400 分子实测 **24.03 分钟**（`1,441.8s`）；完整 `0.517/0.520` 在各后期阶段设有 `8.0h–8.75h` 硬安全线。因此任何新增推理通道都必须遵循 **难例分诊原则**，且总推理目标严格压在 **≤ 6.5 小时**（留足 2.5 小时防 Kaggle 机器波动掉阶段）。

---

## 4. `kaggle-score-climb` 结构类比与 GM 经验迁移

严格按 `improvement-plan-protocol.md` 阶段 2 检索并标注证据等级与失效边界：

1. **`cafa-5-protein-function-prediction`**（science/Research，1st GOCurator 私榜 `0.61623`，证据等级：**自述+图证，高**）
   - **机制**：面对极端庞大结构/标签空间，将序列、3D 结构、文献文本、网络拆为 9 个**独立正交组件**，再用 **Learning-to-Rank（LTR）融合**；且发现不做物种/域过滤时网络信息反而拖累融合。
   - **本场映射**：CASMI 2026 的多通道（直检 + Analog + FPNet + DreaMS-MSAlign + 物理碎片 + ICE/GL/负离子正演 + 分子网络 + NP 先验）高度同构，必须从“14 层串行覆写”升级为 **组件化 + LTR 统一融合**。
   - **失效条件**：各组件之间若共享同一训练泄露或高度共线，LTR 会过拟合泄露通道（对应 `full1` 0.928 vs leak-free 0.589 陷阱）。
2. **`kaggle-llm-science-exam`**（nlp/Featured，MAP@3，1st `0.933` / 3rd `0.9286` / 5th `0.926`，证据等级：**原文数字+公开核，高**）
   - **机制**：① 3rd 单项最大跃升 **`+0.015`** 来自**同分布硬负样本精调 Reranker**；② 5th 在 9h 预算下采用 **难例分诊**（快模型扫 100% → 重模型只打低置信 40% → 超重模型打最难 5%）；③ 4th/5th 冻结脱离训练分布的“够难验证集”。
   - **本场映射**：检索 Recall@25/100 决定天花板，但当前最大边际收益是 **硬负样本（同分子式异构体）精调 Reranker** + **Class-1 免正演的难例分诊**。
   - **失效条件**：若分诊阈值把假阳性 Class-1 错放跳过，会直接损失 Rank-1（需在 Clean CV 上严格校准高置信门限，如 direct entropy sim ≥ 0.85 且 margin 显著）。
3. **`google-universal-image-embedding`**（cv/Research，1st `#359316`，证据等级：**自述+时间线数字，高**）
   - **机制**：**域内预训练大骨干 + 轻量度量学习头（ArcFace/对比损失）仅训 6 epoch** 即从 `0.499` 跃升至 `0.560`（`+0.061`）。
   - **本场映射**：直接盘活磁盘上 2,400 万谱图预训练的 **DreaMS**（1024 维嵌入）+ 轻量 **InfoNCE/Listwise 投影头**（MSAlign 路线），避免从零重训谱图编码器。
   - **失效条件**：MassSpecGym 重叠结构会虚高评估分；必须只在 MassSpecGym-disjoint 子集上验收。
4. **GM 高复现决策项（`people-tensions.md` & `undercovered-domains.md`）**：
   - **`playground-series-s5e4#575784-02`（`@cdeotte`，A 级，T6 裁决）**：当存在**场景切换（Class 1/2/3、正负离子）与通道缺失**时，**非线性 stack 明显优于线性融合**。
   - **`czii-cryo-et-object-identification#561510-04`（`@christofhenkel`，A 级，严 11）**：跨模型融合前先做 **rank matching**（把 B 的分数映射到 A 的同秩分布），消除校准错位。
   - **`rogii-wellbore-geology-prediction#733181-04`（`@cdeotte`，A 级，严 9）**：编码 agent 最常见隐蔽坑是“公开代码与本地划分不一致导致隐性泄露”，一切增益必须过跨家族独立审计。

---

## 5. 目标系统架构（端到端五层设计）

```mermaid
flowchart TD
    Q["Query Molecule (1-16 timsTOF MS/MS, Pos/Neg, 10 Adducts)"] --> L1["L1: RDKit 2026.03.3 Metric Key + Cross-Adduct ppm Self-Calibration"]
    L1 --> L2["L2: Top-100 Unified Candidate Pool (TrainLib + ExtLib + COCONUT + PubChem + Analog + Tail VT)"]
    L2 --> T{"Hard-Example Triage Gate"}
    T -->|"High-Conf Class-1 Direct Hit"| FAST["Fast Path: Lock Rank-1 + Light Rerank (Save GPU Time)"]
    T -->|"Class-2 / Class-3 / Isomer Ambiguous"| L3["L3: Orthogonal Multi-Channel Scoring (Top-50 Depth)"]
    L3 --> C1["Ch-A: Direct/ExtLib Entropy + Analog + N-1c Network"]
    L3 --> C2["Ch-B: Fold-Safe FPNet + DreaMS-MSAlign Listwise Head (NEW)"]
    L3 --> C3["Ch-C: Physical Structural Fragments (FRNet Unlocked + spectra_chemistry AUC 0.757)"]
    L3 --> C4["Ch-D: Fixed Forward MS/MS (ICEBERG 2.1 + GLACIER + Zero-NIST Neg/Dual GNN)"]
    C1 & C2 & C3 & C4 --> L4["L4: Query-Relative Nonlinear Listwise Meta-Reranker (LGBM LambdaRank + CatBoost + SetMLP)"]
    FAST --> L4
    L4 --> L5["L5: Rank-Matching Calibration + Conformal Uncertainty-Gated Prior + Spectral-Permutation Audit -> Top-25"]
```

---

## 6. 候选改进假设（全部已预注册于 [plan_tracker_v2.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/plan_tracker_v2.json)）

按 `kaggle-score-climb` **期望收益 / 小时** 排序；任何实验遵循 **两段漏斗（Stage 1 双队列 Fold-0 快筛 → Stage 2 全 5 折 + 光谱置换审计 + `agent_audit.py`）**。

| ID | 假设（一句话） | 核心机制 | 类比与实测证据 | 证伪实验（单变量对照） | 期望收益 | 成本 | 主要风险 | Kill 标准（已冻结） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **H0** | **先建 Clean 双队列验证标尺 + 光谱置换审计** | 用 RDKit 2026.03.3 scorer key + `identity/scaffold` 5 折 + MassSpecGym 28,929 结构排除掩码，建立 `Cohort A (250 NP 移库)` 与 `Cohort B (5×500 非 e180 天然产物)`，并测 `0.517/0.520` 现通道基线 | `kaggle-llm-science-exam` 4th/5th；`#762779` 泄露 CV 0.75→0.109 | 断言 held-out 参考谱自匹配 = 0、MassSpecGym 交集 = 0、官方 metric 单测全过 | 解锁全部后续可靠决策 | 2–3h CPU | Cohort 与隐藏 Class 比例差异 | 存在任意 self-match 或官方 metric 不一致即阻断 |
| **H1** | **修复 2-isomer Z-Score 平局 Bug + 解锁 `FRNet` & `spectra_chemistry` 物理碎片进 Rank 1–2** | 用 raw/calibrated 差值替代 2 元组恒平局的 z-score；解除 `fr_model.pt`（MRR `0.8892`）的 Rank 1–2 锁定，并显式引入零泄露 `structural_intensity`（AUC `0.757`）与中性丢失匹配 | 源码实证 `kozykappa_0520` Cell 36 缺陷；`arXiv:2611.28096` 质量可行性 `+2.52 R@1` | 固定候选池，A=现 `0.520` 同式规则，B=修复 2-isomer+解锁 FRNet+物理碎片（同折对照） | `+0.006 ~ +0.014` | 3–5h | 放松 Rank-1 保护伤及 Class-1 高置信头名 | **MDE `< 0.008`** 或 5 折胜 `< 4` 或 Class-1 Top-1 下降 `> 0.002` |
| **H2** | **Top-100 统一候选池 + 场景感知非线性 Listwise Meta-Reranker** | 取消中途 25 截断与 14 层串行覆写；合并上游 Top-100（RDKit 2026.03.3 去重），构造 Query-Relative 组内特征 + 跨加合态 ppm 漂移残差，训练 LGBM LambdaRank + CatBoost QuerySoftMax（GPU）+ 轻量 SetMLP（本地完整持久化 5 折 OOF 与特征表） | `cafa-5` 1st（多组件+LTR `0.61623`）；`llm-science-exam` 3rd（`+0.015`）；`s5e4#575784-02` T6 | 固定上游通道，A=14 层串行启发式，B=5 折嵌套 OOF Meta-Reranker（同折+光谱置换审计） | **`+0.012 ~ +0.025`** | 8–12h（4080 32G+12核） | 过拟合库先验 / 训练-测试特征漂移 | **MDE `< 0.012`** 或折胜 `< 4` 或置换审计显示增益主要来自先验 |
| **H3** | **DreaMS-MSAlign 对比/Listwise 跨模态对齐通道** | 冻结磁盘已有 `DreaMS`（115.4 万 Enveda180 嵌入 + 386 MB 模型），在 RTX 4080 32 GB 上以更大 InfoNCE batch size 训练注入加合态/CE 的轻量投影头，用 **Focal / InfoNCE Listwise 损失**替代 BCE，提供与 FPNet 正交的深度打分 | `arXiv:2605.19752`；`arXiv:2602.16507`；`google-universal-image-embedding` 1st（`+0.061`） | 在 H2 特征中仅增加 DreaMS-MSAlign 得分（同 5 折，仅看 MassSpecGym-disjoint 净增） | **`+0.010 ~ +0.020`** | 6–10h（4080 32G 训 3–5h） | MassSpecGym 预训练泄露导致评估虚高 | **MDE `< 0.010`**（MassSpecGym-disjoint）或折胜 `< 4` |
| **H4** | **Class-1 难例分诊（正演扩深至 Top-50）+ 零 NIST 负离子/双模式正演 GNN** | 对高置信 Class-1 直检免正演，把省下的 Kaggle GPU 预算集中喂给难例分子的 Top-50 候选；并用 MIT 开源 FIORA 架构借助 32 GB VRAM 基于 `train.parquet` 自训（或验证无 NIST FIORA-OS）补齐负离子/非 `[M+H]+` 盲区 | `llm-science-exam` 5th 难例分诊；`Nature Comms 2025` FIORA；`dennis6886` 超时掉 `0.497` 教训 | ① 对比 Top-25 vs 分诊 Top-50 的 MRR 与耗时；② 负离子子集对比有无新正演通道 | `+0.008 ~ +0.018` | 8–12h（4080 32G+Kaggle） | 分诊误跳伤 Rank-1；外部权重混入 NIST 违规 | **MDE `< 0.008`** 或负离子子集无正增或总耗时 `> 7.0h` |
| **H5** | **不确定性保形门控先验替代 `1.10*docs` 盲目热度叠加** | 用 MS2 预测熵/Top-1-2 margin 驱动的保形门控控制 `docs + NPX` 权重，只在谱图信息不足时温和介入，消除无谱图覆盖 Rank-1 的私榜崩盘风险 | `kozykappa_0520` Cell 35 源码审计；`arXiv:2611.28096`；`bioRxiv 2026.03` 保形门控 | A=硬 `1.10*docs` overlay，B=不确定性门控先验；在**罕见/冷门天然产物子群**与置换审计对照 | `+0.005 ~ +0.015`（主防私榜回撤） | 3–4h | 公榜常见分子上小幅波动 `-0.002` | **MDE `< 0.005`** 或罕见分子子群下降或 MS2 贡献占比未提升 |
| **H6** | **Rank-Matching OOF 爬山融合 + 双终选合规/私榜对冲** | 跨家族 OOF 先做 `@christofhenkel` rank matching 再爬山融合；对真实高冲突 Rank-1 分量做期望 MRR 全局指派；按 Producer/Consumer 封装并构建双终选对冲 | `czii#561510-04`（严 11）；`s3e14` 爬山；`submission-portfolio.md` | 5 折嵌套 OOF 对比单强模型 vs rank-matching 融合；Kaggle 离线全量压测 | `+0.005 ~ +0.012` | 4–6h | 融合过拟合小 OOF；离线依赖遗漏 | **MDE `< 0.005`** 或 `agent_audit.py`/`submission_guard.py` 任一 FAIL |

---

## 7. 11 天冲刺路线与提交额度规划（12/3 – 12/14）

> **关键日程红线**：**2026-12-07（4 天后）**为 Entry / Team Merger Deadline，请务必确认账号已完成规则接受且有有效计分提交（当前已有 `59271557` 计分 `0.517`）。

| 日期 | 阶段 | 核心交付与主线 | 提交额度使用（需用户逐次审批） |
| --- | --- | --- | --- |
| **Day 1（12/3 晚–12/4）** | **基建封口 + 快赢验证** | 完成 **H0（WO-02）** Clean 双队列标尺与置换审计 + 跑出 **H1（WO-03）** 2-isomer Bug 修复与 `FRNet`/物理碎片解锁；同步在 Clean CV 评测 `kozykappa_0520` overlay 的先验作弊度 | **0–1 次**（仅当 H1 过 Stage 2 且净增 ≥ `+0.008` 时申请 1 次验证） |
| **Day 2–4（12/5–12/7）** | **主杠杆 #1：Meta-Reranker** | 执行 **H2（WO-04）**：拉通 Top-100 统一候选池特征提取 + 5 折嵌套 OOF LGBM LambdaRank / CatBoost QuerySoftMax / SetMLP；达成 12/7 中期里程碑冻结 | **1–2 次**（验证 H2 相对 `0.517/0.520` 跨过 `0.015` 噪声带） |
| **Day 5–7（12/8–12/10）** | **主杠杆 #2：正交新信号** | 并行推进 **H3（WO-05：DreaMS-MSAlign 4080 32G 大 batch 训练 + Producer Dataset 上传）** 与 **H4（WO-06：Class-1 难例分诊 Top-50 + 零 NIST 负离子 GNN 正演）**，逐一注入 H2 Reranker 验证 MassSpecGym-disjoint 净增 | **2–3 次**（每次严格单变量 A/B，只投过 Stage 2 门禁的方案） |
| **Day 8–9（12/11–12/12）** | **融合、门控与合规清线** | 执行 **H5（不确定性门控先验）** + **H6（Rank-Matching 爬山融合）**；同步构建 **Slot 2 100% 干净可复现管线**（剥离 `#764288` 争议资产） | **2–3 次**（确认两个终选候选均在 Kaggle 离线 `≤ 6.5h` 跑通并拿到计分） |
| **Day 10–11（12/13–12/14）** | **48h 冻结收官** | **严格执行最后 48 小时不引入新方法铁律**：重跑最终 Consumer Notebook、跑全套 `agent_audit.py` + `submission_guard.py --strict` + `endgame_checklist.md`，锁定最终 2 个提交并归档复盘 | **0–1 次**（仅限修复格式/超时异常） |

---

## 8. 风险、合规与双终选组合（Shakeup + 溯源双重对冲）

### 8.1 合规与溯源护栏（一票否决项）
1. **NIST 零容忍**：严禁使用 NIST 数据或任何基于 NIST 训练的预训练权重（例如原版 FIORA NIST'17 checkpoint 禁用；仅允许用 MIT 架构从 `train.parquet` 自训或使用严格核实零 NIST 的开源权重）。
2. **第三方数据集溯源风险（`#764288` / `#764183`）**：社区已质询 `prvsiyan/casmi26-ranker-features`、`megayak/casmi26-simulated-ranker-rows`、`ahmedberatozer/casmi26-pubchem-tier`、`dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` 缺乏完整公开生成脚本。
   - **我们的对策**：新训练的 H2/H3/H4 模型全部由我们自己的脚本直接从官方 `train.parquet` + 明确开源许可的一级数据源（MassBank harmonized、COCONUT CC0、GNPS、MIT DreaMS/ICEBERG/GLACIER）生成并留存完整复现代码。
3. **禁止全自动提交**：严格遵守 `agent-kaggle-playbook.md`（`birdclef-2026` 101st 因全自动提交被取消资格的教训）——**Codex 与我绝不自动触发 Kaggle 提交，每次提交必须由你人工审批**。

### 8.2 最终 2 个提交槽位对冲策略（`submission-portfolio.md`）
- **终选槽位 1（高上限冲金主方案）**：增强全通道融合版——在验证过的最强底座上接入 **H1（修复 2-isomer + FRNet/物理碎片）+ H2（Top-100 非线性 Listwise Meta-Reranker）+ H3（DreaMS-MSAlign）+ H4（分诊 Top-50 + 负离子正演）+ H5/H6（门控先验 + Rank-Matching 融合）**，追求最高期望私榜 MRR@25。
- **终选槽位 2（高稳健 + 100% 溯源合规对冲方案）**：**完全脱离 `#764288` 争议第三方数据集、弱化文档热度先验、低方差稳健融合版**——既对冲 276 分子私榜分布偏移（shakeup），又在极端奖牌/溯源复核场景下提供 100% 独立可复现的保险单。

---

## 9. 三层协作规格与可执行 Codex 工单队列（WO-02 ~ WO-06）

按 `agent-kaggle-playbook.md` §3.7 落地 **跨家族双审 + 两段漏斗**：
- **Codex 执行位配置**：`codex exec resume --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check -m deepseek-flash -c model_reasoning_effort="medium|high" 01a237e4-583d-7fe2-8945-41d73815ab87`（**永不更新 Codex 版本**；工程/脚本用 `medium`，建模/排错用 `high`）。
- **独立审计门（我 Gemini 执行）**：每单验收必查 ① 代码 diff 核实无幻觉改动；② `oof_report.py` 配对 bootstrap CI；③ `agent_audit.py`（长度/NaN/行序/折哈希/单特征泄露烟雾测试）；④ `plan_tracker.py record && judge` 自动判定 `PROMOTE / KILL / INCONCLUSIVE`；⑤ 线程与存储规范检查（CPU 并发 `≤ 12`，本地 113 GB 空间规范沉淀 `oof/` 与 `models/`）。

### 待批复即刻启动的工单序列

| 工单 | 对应假设 | Codex 思考强度 | 明确交付物（可检查文件） | 预算上限 | 停止 / 回滚条件 |
| --- | --- | --- | --- | --- | --- |
| **WO-02** | **H0**（Clean 标尺） | `high` | ① `src/clean_eval.py` + `tests/test_clean_eval.py`（RDKit 2026.03.3 metric key、Cohort A/B 冻结索引、28,929 MassSpecGym 排除掩码、光谱置换审计，`nproc=12`）；② `experiments/clean-eval-v1/baseline_scores.json`（含 `0.517` 现通道与 `kozykappa_0520` overlay 的置换审计分） | 3h / 磁盘 `< 2 GB` | 任一 self-match > 0 或官方 metric 单测失败 |
| **WO-03** | **H1**（修 Bug + 解锁物理碎片） | `high` | ① `src/isomer_rerank_v2.py`（修复 2-isomer z-tie + 接入 `fr_model.pt` Rank 1-2 + `spectra_chemistry` 物理碎片）；② Cohort A/B 配对 OOF（落盘 `oof/`）+ `oof_report.py` 报告 + 更新 `plan_tracker_v2.json` | 5h / 磁盘 `< 2 GB` | 5 折均值 `< +0.008` 或 Class-1 Top-1 掉 `> 0.002` |
| **WO-04** | **H2**（Top-100 + Meta-Reranker） | `high` | ① `src/build_top100_features.py`（全字段 Query-Relative + 跨加合态 ppm 残差 + 多通道表，完整持久化至 `data/`）；② `src/train_meta_reranker.py`（5 折嵌套 OOF LGBM LambdaRank + CatBoost GPU + SetMLP，OOF 与权重完整留存 `oof/` & `models/`）；③ 置换审计与特征重要性报告 | 12h / 磁盘 `< 15 GB` | Stage 1 Fold-0 `< +0.005` 直接停；全折 `< +0.012` 回滚 |
| **WO-05** | **H3**（DreaMS-MSAlign） | `high` | ① `src/train_dreams_msalign.py`（RTX 4080 32 GB 上以大 batch InfoNCE/Listwise 训练加合态/CE 条件对齐头，386 GB RAM 缓存 4.73 GB 嵌入，严格屏蔽 MassSpecGym）；② 5 折检查点留存 `models/` + 导出私有 Kaggle Dataset + 注入 H2 增量测试 | 10h / 磁盘 `< 5 GB` | MassSpecGym-disjoint 净增 `< +0.010` 淘汰 |
| **WO-06** | **H4 + H5 + H6**（分诊/负离子/融合） | `high` | ① Class-1 难例分诊模块 + Top-50 正演压测；② 借助 32 GB VRAM 训练零 NIST 负离子/双模式 GNN；③ 基于完整本地 `oof/` 账本做不确定性保形门控 + Rank-Matching 融合 + Producer/Consumer 双终选 Notebook | 18h / Kaggle 离线 `< 6.5h` | 任何 NIST 疑点、超时 `> 7h` 或 `agent_audit.py` FAIL |

---

### 方案自检结论
- `kaggle-score-climb/scripts/doctor.py`：**16 PASS / 1 WARN（允许外链）/ 0 FAIL**；
- `plan_tracker_v2.json`：H1–H6 全部预注册冻结完毕，当前均为 `PENDING`（硬件升级不改动冻结 MDE）；
- 合规审查：无 NIST 依赖，已纳入 `#764288` 第三方溯源风险双槽位对冲，严禁自动提交；
- 硬件与磁盘（2026-12-03 20:10 核验）：**RTX 4080 32 GB VRAM + 12 核 CPU + 386 GB 可用内存 + `/root/autodl-tmp` 113 GB 可用空间**，本地已可完整留存 5 折 OOF、全量特征表与多家族模型检查点，上 Kaggle 仍严格遵循 Producer/Consumer 拆分。
