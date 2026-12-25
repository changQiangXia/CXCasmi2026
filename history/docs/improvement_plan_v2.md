# Enveda CASMI 2026 — Master Improvement Plan v2

> **制定日期**：2026-12-03（距报名/组队截止 4 天，距最终提交截止 11 天）  
> **方法论底座**：`kaggle-score-climb`（264 场案例 + 364 条 GM 断言 + `lb_noise.py` + `plan_tracker.py`）× `agentic-kaggle-skill` × `nvidia-kaggle-skill`  
> **治理架构**：三层双审体系——用户（最高统筹/审批提交） → Antigravity Gemini（研究主管/独立审计） → Codex `deepseek-flash` 主会话 `01a237e4-583d-7fe2-8945-41d73815ab87`（执行位，禁止升级 CLI，禁止未经批准提交）  
> **预注册台账**：`experiments/plan_tracker_v2.json`

---

## 1. 事实底座（Competition Card & 诊断）

### 1.1 赛事与评测硬约束（证据等级：官方）

| 维度 | 核实事实 |
| --- | --- |
| **竞赛** | `enveda-CASMI26-molecule-id-mass-spectra`（Featured Code Competition，总奖金 $50,000，冠军 $16,000，6,629 队） |
| **任务与指标** | 为每个未知分子从 1–16 条 timsTOF LC-MS/MS 谱图输出最多 25 个有序 SMILES，指标为 **MRR@25**（仅首个命中计 `1/rank`，Rank-1=1.0、Rank-2=0.5、Rank-3=0.333，**Rank-1 vs 2 单步价值 0.500**） |
| **结构匹配口径** | 锁定 **RDKit 2026.03.3**：`RemoveStereo -> TautomerCanonicalize -> InChIKey[:14]`。注意：`train.parquet` 自带 `inchikey14` 列与官方 metric key 存在约 **1.6%（4,467 条）错位**（`#762746`） |
| **数据规模** | `train.parquet`：2,539,608 条谱、275,810 唯一存储 InChIKey14（274,195 官方 scorer key）、11 个谱库（含 1,153,785 条合成小分子 `enveda-180` + 250 分子 1,184 谱 `enveda-np-examples` timsTOF 天然产物）。隐藏测试集：约 400 个互不相同天然产物/类天然产物分子（约 1,500–2,500 谱，10 种加合态、正负双离子模式），Public/Private ≈ **31% / 69%**（约 **124 / 276 分子**） |
| **测试三类新颖度** | Class 1（有公开参考谱）、Class 2（在 PubChem/COCONUT 中无公开谱）、Class 3（不在 PubChem 的新结构）；比例隐藏 |
| **平台约束** | 纯 Notebook 提交，**离线无网**，CPU/GPU 均 **≤ 9 小时**；每日 5 次提交；最终选 **2 个提交**；**Entry/Merger 截止 2026-12-07 23:59 UTC**，**最终截止 2026-12-14 23:59 UTC** |
| **合规红线** | `#750330`（官方）：允许开源含非商用（CC-BY-NC）数据；**严禁 NIST 数据及其衍生模型权重**（包括原版基于 NIST'17 训练的 FIORA 权重）。`#764288`（2026-12-02）：社区已质询 4 个热门第三方数据集的溯源可复现性（详见 §8） |

### 1.2 实时榜单与 Public LB 噪声精算（2026-12-03 实测）

| 榜位 | 队伍 / 来源 | Public MRR@25 | 与我方当前 `0.517` 差距 | 备注 |
| --- | --- | ---: | ---: | --- |
| `#1` | `pjmathematician` | **0.573** | `+0.056` | 榜首 |
| `#2` | `Shehab Alshehabi` | **0.570** | `+0.053` | — |
| `#3` | `Legends` | **0.557** | `+0.040` | — |
| `#10` | `trust CV !!` | **0.541** | `+0.024` | 前十线 |
| `#20–22`（金牌线） | `snehal` / 金牌边界 | **0.533–0.536** | **`+0.016~+0.019`** | 较旧文档 0.529 已上移 |
| `#151`（公开天花板） | `kozykappa` / `ozertuu`（12-03 验证） | **0.520** | `+0.003` | 152 队扎堆 0.520 |
| **我方当前锚点** | `59271557`（exact 0.517 baseline） | **0.517** | `0.000` | C1/C2 均已证实零增益结案 |

`kaggle-score-climb/scripts/lb_noise.py` 精算（`n_test=400, public=31%, sd=0.44`）：
- Public LB SE ≈ **`0.03951`**（95% 区间 `±0.07745`），Private LB SE ≈ `0.02648`；
- $\rho=0.96$ 时，**95% 双侧 MDL = `0.01468`**（跨家族 $\rho=0.95$ 时 **`0.01642`**）；
- `+0.005` 差距的私榜反转概率高达 **`25.2%`**（`#762779` 独立重采样 `+0.005` 纯噪声出现率 `45.3%`）。

---

## 2. 公开区深度差分审计（2026-12-03 实时情报 + 源码级审计）

### 2.1 实时公开核真实计分核验

| Public Kernel | 标题宣称 | **SDK 核验实得** | 核心增量与真相 |
| --- | --- | ---: | --- |
| `ozertuu/casmi26-0-517-from-peaks-to-structures` | 0.517+ | **0.520** | V66AG + ExtLib2 GNPS + FR 3-25 + APRIOR/UNIQ/NPX/NPF/E180X + VT + ICEBERG/GLACIER |
| `kozykappa/casmi26-lb-0-520-v66ag-overlay-ice-gl` | 0.520 | **0.520** | 精确 `0.517` 后追加两步：① `formula_consensus` 文档热度 overlay；② 受保护 ICE+GL（`#764460`） |
| `kozykappa/casmi26-lb-0-520-v66ag-nlc-overlay-ice-gl` | 0.520 | **0.520** | 加 NLC 无变化（实证 NLC 为中性） |
| `dennis6886/casmi26-parent-spectrum-reranking` | 0.517 | **0.517** | 我方锚点；但在 `alexchilton` 账户因 wall-clock 丢后期阶段两次掉至 `0.497` |
| `alexchilton/casmi26-0-520-what-moved-the-board-78-arms` | 0.520 | **0.514**（页面） / `0.520`（59278264） | **215 提交 / 78 单旋钮铁证**：仅 5/78 增益 `>+0.002`，27 平，**42 跌**（最惨 `-0.047`） |
| `dfenglei/casmi26-p520-fork` / `josepedrosolano/casmi26-p518ag` | 0.520 / 0.518 | **0.503 / 0.496** | 标题虚高 |

### 2.2 源码级挖出的 `0.520` 五大结构性漏洞

1. **2-isomer 同分子式组在 ICE+GL 中永远平局（数学 Bug）**：`kozykappa_0520` Cell 36 用 `z(rank) + 0.5*z(ICE) + 0.5*z(GL)`；2 元组 z-score 恒为 `(+1, -1)`，总分恒 `(0, 0)` 平局，**永远无法交换 Rank 1/2**。
2. **`0.517 -> 0.520` 的 Overlay（Cell 35）完全不看质谱**：`signal = 0.75*mass_score + 0.50*consensus + 1.10*docs`，纯靠 PubMed/LOTUS/PubChem 热度重排并可换 Rank-1，对冷门/新天然产物私榜风险极高（`arXiv:2611.28096`）。
3. **14 层串行覆写 + 中途截断丢真值 + 锁死 Rank 1–2**：`submission_before_agree` 实测曾丢 8/12 真值；`fr_model.pt`（`val_masked_leak=0`，MRR `0.88919`）被锁在 Rank 3–25；`spectra_chemistry` 物理碎片表（`structural_intensity` AUC `0.75686`）完全未直接接入 `0.517/0.520`。
4. **负离子模式盲区 + 算力错配**：GLACIER 仅收 `[M+H]+`（及少量正离子代理），负离子与 `[M+Na]+` 零正演信号；饱和 Class 1 浪费 GPU 导致难例仅扫 Top-25 且有超时丢阶段风险。
5. **缺失 DreaMS / Contrastive-Listwise 跨模态通道**：`0.520` 全靠旧 BCE FPNet；而本地已存 `Enveda180_DreaMS_embeddings.npy`（4.73 GB）与 `embedding_model_state_dict.pt`（386 MB）。

---

## 3. 本地资产、算力与磁盘硬审计

- **切分与防泄露**：`splits/structure_folds.parquet`（275,810）+ 外部 `casmi26-identity-disjoint-validation-folds`（274,195 scorer key，含 4,364 alias 归一）；`MassSpecGym_DreaMS_meta.pkl` 提供 **28,929 个唯一 InChIKey** 作为预训练重叠排除掩码。
- **核心建模资产**：`Enveda180_DreaMS_embeddings.npy` `(1153785, 1024)`、`fr_model.pt`（768k 参数，训 53 min / 1.9 GB VRAM）、`spectra_chemistry/*.csv`、`sim_rank_rows_*.npz` `(399790, 51/39)`、`ICEBERG 2.1`、`GLACIER`、`FPNet`（含 leak-free）、`VT 47.7M`、`PubChem 105.9M`、`ExtLib GNPS`。`oof/` 与 `models/` 当前为空。
- **硬件与磁盘现状（2026-12-03 20:10 升级核验）**：**RTX 4080（32 GB 显存，可用 32.2 GB，0% 占用）+ 12 核 CPU + 386 GB 可用内存 + `/root/autodl-tmp` 150 GB（可用 113 GB）**。原 13 GB 磁盘紧箍咒已解除：本地可完整持久化 5 折结构互斥 `oof/`、全字段 Top-100 特征表与多模型家族检查点；CPU 并发统一按 `nproc=12` 上限控线程，CatBoost/SetMLP/InfoNCE/GNN 充分利用 32 GB VRAM 放大 batch size；上 Kaggle 推理仍保持 Producer/Consumer 拆分并压在 `≤ 6.5h`。

---

## 4. 结构类比与 GM 经验迁移

1. **`cafa-5-protein-function-prediction`**（1st GOCurator 私榜 `0.61623`，自述+图证，高）：多源组件化 + Learning-to-Rank 融合；网络通道需做域过滤防拖累。
2. **`kaggle-llm-science-exam`**（MAP@3，1st `0.933` / 3rd `0.9286` / 5th `0.926`，原文数字+公开核，高）：硬负样本精调 Reranker 单项 `+0.015`；9h 预算靠难例分诊；冻结脱离训练分布的硬验证集。
3. **`google-universal-image-embedding`**（1st `#359316`，自述+数字，高）：域内预训练大骨干 + 轻量度量学习头 6 epoch 跳 `+0.061`（映射 DreaMS-MSAlign）。
4. **GM 高复现决策项**：`playground-series-s5e4#575784-02`（`@cdeotte` A 级，场景切换+通道缺失时非线性 stack 优于线性）；`czii-cryo-et-object-identification#561510-04`（`@christofhenkel` A 级严 11，rank matching 消除校准错位）；`rogii#733181-04`（`@cdeotte` A 级严 9，严查 agent 划分不一致隐性泄露）。

---

## 5. 预注册候选改进假设（`experiments/plan_tracker_v2.json`）

| ID | 假设 | 期望收益 | 成本 | MDE（冻结） | 折胜门槛 | 核心 Kill 标准 |
| --- | --- | --- | --- | ---: | ---: | --- |
| **H0** | 建 RDKit 2026.03.3 双队列 Clean 标尺（Cohort A 250 NP + Cohort B 5×500 非 e180）+ MassSpecGym 28,929 掩码 + 光谱置换审计 | 解锁全部决策 | 2–3h | — | — | 存在任意 self-match 或官方 metric 不一致 |
| **H1** | 修复 2-isomer Z-Score 平局 Bug + 解锁 `FRNet` & `spectra_chemistry`（`structural_intensity` AUC `0.757`）进入 Rank 1–2 | `+0.006~+0.014` | 3–5h | `0.008` | `≥4/5` | 均值 `<0.008` 或 Class-1 Top-1 掉 `>0.002` |
| **H2** | Top-100 统一候选池 + Query-Relative 非线性 Listwise Meta-Reranker（LGBM LambdaRank + CatBoost + SetMLP） | `+0.012~+0.025` | 8–12h | `0.012` | `≥4/5` | 均值 `<0.012` 或光谱置换审计显示偷吃先验 |
| **H3** | DreaMS-MSAlign 加合态/CE 条件对比/Listwise 投影头（4080 32G 大 batch 训 3–5h，MassSpecGym-disjoint 验收） | `+0.010~+0.020` | 6–10h | `0.010` | `≥4/5` | MassSpecGym-disjoint 净增 `<0.010` |
| **H4** | Class-1 难例分诊（正演扩深至 Top-50）+ 零 NIST 负离子/双模式正演 GNN（MIT FIORA 架构重训于 `train.parquet` 或验证零 NIST FIORA-OS） | `+0.008~+0.018` | 8–12h | `0.008` | `≥4/5` | 负离子子集无正增或总推理 `>7.0h` |
| **H5** | 不确定性保形门控先验替代 `1.10*docs` 盲目热度叠加 + 光谱置换校准 | `+0.005~+0.015` | 3–4h | `0.005` | `≥4/5` | 罕见分子子群下降或 MS2 贡献占比未升 |
| **H6** | Rank-Matching OOF 爬山融合 + 期望 MRR 全局指派 + 双终选合规/私榜对冲 | `+0.005~+0.012` | 4–6h | `0.005` | `≥4/5` | 均值 `<0.005` 或 `agent_audit`/`submission_guard` FAIL |

---

## 6. 11 天执行顺序与双终选组合

- **Day 1（12/3–12/4）**：H0（WO-02）+ H1（WO-03）；确认 12/7 Entry 规则已接受。
- **Day 2–4（12/5–12/7）**：H2（WO-04）Top-100 统一池 + 非线性 Meta-Reranker，完成中期冻结。
- **Day 5–7（12/8–12/10）**：并行 H3（WO-05 DreaMS-MSAlign）+ H4（WO-06 难例分诊 Top-50 + 零 NIST 负离子 GNN）。
- **Day 8–9（12/11–12/12）**：H5 门控先验 + H6 Rank-Matching 融合 + Slot 2 干净合规管线。
- **Day 10–11（12/13–12/14）**：48h 冻结期，离线压测 `≤6.5h`，过全套审计，锁定 **双终选**：
  - **Slot 1**：高上限增强全通道融合（冲金）；
  - **Slot 2**：100% 脱离 `#764288` 争议资产、弱化文档先验的干净可复现融合（防私榜 shakeup + 防溯源复核风险）。

---

## 7. Codex 工单队列（WO-02 ~ WO-06）

所有工单统一经由 `codex exec resume --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check -m deepseek-flash -c model_reasoning_effort="medium|high" 01a237e4-583d-7fe2-8945-41d73815ab87` 派发，执行两段漏斗（Fold-0 快筛 -> 全 5 折严筛）与跨家族审计（Codex 执行、Gemini 独立复算），严禁自动提交与 NIST 数据。

- **WO-02（H0，high）**：建 `src/clean_eval.py` + 单测 + `experiments/clean-eval-v1/baseline_scores.json`（含 `0.517` 与 `kozykappa_0520` overlay 置换审计，`nproc=12`）。
- **WO-03（H1，high）**：建 `src/isomer_rerank_v2.py`（修 2-isomer z-tie + 解锁 `fr_model.pt` Rank 1-2 + 接 `spectra_chemistry`）并过 5 折对照，OOF 落盘 `oof/`。
- **WO-04（H2，high）**：建 `src/build_top100_features.py`（全字段持久化 `data/`）+ `src/train_meta_reranker.py`（5 折嵌套 OOF LGBM + CatBoost GPU + SetMLP，完整留存 `oof/` & `models/`）。
- **WO-05（H3，high）**：建 `src/train_dreams_msalign.py`（RTX 4080 32 GB 上以大 batch InfoNCE/Listwise 训练条件对齐头，严格 MassSpecGym-disjoint 验收，留存 `models/` 并导出私有 Dataset）。
- **WO-06（H4–H6，high）**：难例分诊 Top-50 + 借助 32 GB VRAM 训零 NIST 负离子 GNN + 不确定性门控 + 基于本地 `oof/` 的 Rank-Matching 融合 + Producer/Consumer 双终选 Notebook。
