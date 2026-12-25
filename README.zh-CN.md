# Enveda CASMI 2026 — 全周期科研、代码与复盘知识归档库 (`CXCasmi2026`)

> **[English](README.md)** | **[简体中文](README.zh-CN.md)**

本仓库是 **Enveda CASMI 2026 — Molecule ID From Mass Spectra**（`enveda-CASMI26-molecule-id-mass-spectra`，**7,425 支队伍、262,000+ 次提交**，评测指标：400 个隐藏 `timsTOF` 天然产物分子的 **MRR@25**，其中 Public `125` 分子 / Private `275` 分子）的完整结构化归档。

仓库面向**长期信息萃取与跨赛复用**（同时服务人类速览与未来 AI Agent 秒级检索）：完整保留零 NIST 核心源码（`src/`、`scripts/`、`tests/`）、13 个里程碑提交 Notebook、全部 50 发线上提交的公私榜法医级复盘、116 份历史调研与 `Codex (xhigh)` 对抗审计记录、可迁移领域与工程 Playbook、中英双语关键词结构化知识卡片，以及 **19 篇官方逐字抓取的顶级选手 Write-up（`#1`–`#24` 全部已公开金牌 + 关键银牌震荡复盘）** 及其横向综述。

---

## 最终战绩与公私榜全景快照

| 路线 / 代表提交 | Kaggle Ref | Public LB | **Private LB** | 震荡 (Priv−Pub) | 较 `0.532` 锚点 (`0.370`) | 关键说明 |
|---|---|---:|---:|---:|---:|---|
| **全期最高独立自研 (`S21 v2`)** | `59458787` | `0.508` | **`0.403`** | `-0.105` | **`+0.033`** | *未选中峰值（约 **#85 银牌区**！）* — 独立 `S20a + 2×S20-XPhys-Fwd384`（20ch Zero-NIST，**未锚定 `0.532`**） |
| **强下游改写版 (`S33b`)** | `59564096` | `0.508` | **`0.395`** | `-0.113` | **`+0.025`** | *未选中* — `0.531` 上独立下游 `D2 + DNX` Adaptive R1 |
| **独立上游版 (`S20a`)** | `59456704` | `0.501` | **`0.394`** | `-0.107` | **`+0.024`** | *未选中* — `S12b + S18a Spec-Long + S19-H1P 80k` |
| **`0.532` 系最高 (`S54-T2`)** | `59830977` | `0.525` | **`0.393`** | `-0.132` | **`+0.023`** | *未选中* — **`BioNP 37→25` 全池 R2–25 重排** + 8 裁判 (`+S55 +S56-v2`)，比 Wave 2 高 `+0.011`！ |
| **`S54-T1A` / `S54-T2B`** | `59828639` / `59833214` | `0.523` / `0.529` | **`0.392` / `0.389`** | `-0.131` / `-0.140` | `+0.022` / `+0.019` | *未选中* — `BioNP 37→25` + 3-Tricks / Zero-ICEBERG R1 |
| **Wave 1 `Clean2`** | `59864509` | `0.532` | **`0.383`** | `-0.149` | **`+0.013`** | 纯 `0.532` + `BioNP Novel-12` + 宽松 `Self3P` R1 (`0.80/0.50`) |
| **Wave 2 Slot 5 `P3 SafePlus` v3** | `59873884` | **`0.537`** | **`0.382`** | `-0.155` | **`+0.012`** | **最高 Public LB & Wave-2 最高 Private LB**（`L3B=OFF` + `cdx` 5 项加固 + `R2-Swap`，验证终局 `cdx` 翻票正确） |
| **Wave 2 `P4 Full` / `P2 TightFull`（官方终榜）** | `59871114` / `59871117` | **`0.537`** | **`0.381`** | `-0.156` | **`+0.011`** | **官方最终排名：`#372` / 7,425 队 (`0.381`)** |
| **公共 `0.532` 逐字节对照锚点** | `59741605` | `0.532` | `0.370` | **`-0.162`** | `0.000` | 公共脚本悬崖（千队扎堆 `#1,200–#1,975`） |
| **金牌区标杆** | — | — | **`0.509` (`#1`) / `0.443` (`#15`)** | — | `+0.139` / `+0.073` | `#1 MarvinTMB 0.509`、`#2 Ignis 0.486`、`#3 Camaro 0.473`、`#4 Jensen 0.465` |

---

## 四层高密度知识库导航

### 第一层：核心复盘、量化台账、Playbook 与机读知识卡片（`archive/`）
- **[`archive/POSTMORTEM_PUBLIC_VS_PRIVATE.md`](archive/POSTMORTEM_PUBLIC_VS_PRIVATE.md)** — **全期最核心文档**：法医级解剖公共 `0.532` 暴跌 `-0.162` 背后的 125 分子公榜过拟合真相，揭示为何独立 `S21 v2` (`0.403`) 与破壳重排 `S54-T2` (`0.393`) 全面胜出，以及"重打一次直冲 `0.46–0.50` 金牌"的四步路线图。
- **[`archive/SUBMISSION_LEDGER.md`](archive/SUBMISSION_LEDGER.md)** & **[`SUBMISSION_LEDGER.csv`](archive/SUBMISSION_LEDGER.csv)** — **全部 50 发提交精确账本**（Public/Private 分数、震荡差、各阶段演进、机读 CSV）。
- **[`archive/MODEL_AND_EXPERIMENT_CATALOG.md`](archive/MODEL_AND_EXPERIMENT_CATALOG.md)** — **模型家族谱系与证伪墓碑库**（覆盖 `S1–S56` 全部自研模型架构与 10 大已证伪/永久封杀方向，防止日后重复踩坑）。
- **[`archive/PLAYBOOKS.md`](archive/PLAYBOOKS.md)** — **四套跨赛可复用 Playbook**：LC-MS/MS 物理建模铁律、抗大震荡验证体系、Kaggle 2×T4 Fail-Closed 工程清单、人类 + 多 AI Agent (`Gemini + Codex`) 红队对抗协作法则。
- **[`archive/KNOWLEDGE_CARDS.jsonl`](archive/KNOWLEDGE_CARDS.jsonl)** — **18 张结构化知识卡片**（每条带中英双语关键词、证据指标、可执行铁律与溯源路径，供人类/未来 Agent 直接 `grep` 或加载）。
- **[`archive/DOCUMENTS_INDEX.md`](archive/DOCUMENTS_INDEX.md)** — `history/` 目录下全部 **116 份历史调研、零泄漏审计与多轮 Codex 辩论文档**的分类标签索引。
- **[`archive/audits/`](archive/audits/)** — 保留关键线上 Kaggle 审计 JSON（Wave 1/2 全绿回执、`wave2_nod2_strict_stack_audit.json`、`final_all_submissions_20261225.json`）。

### 第二层：顶级选手 Write-up 全景抓取与深度对比（`writeups/`）
- **[`writeups/TOP_SOLUTIONS_SYNTHESIS.md`](writeups/TOP_SOLUTIONS_SYNTHESIS.md)** — **19 篇顶队方案横向综述（`#1`–`#24` 全部已公开金牌 + 6 篇高价值银牌复盘）**，系统提炼金牌军团突破 `0.44–0.51` 的 **6 大决胜支柱**（千万级合成谱数据飞轮、真 Class-3 生成与碎片重组、近亿级 PubChem 检索与 RDKit 先去立体再互变异构铁律、单峰轴向与 80ch 成对精排、彻底剥离公共栈与 `Enveda-180` 捷径、抗公榜诱惑的 1+1 正交终选）并逐维对标我方差距。
- **[`writeups/notes/`](writeups/notes/)** — 逐队精读结构化笔记：[`#1 MarvinTMB`](writeups/notes/rank01_MarvinTMB.md)、[`#2 Ignis in Specu`](writeups/notes/rank02_Ignis_in_Specu.md)、[`#3 Camaro`](writeups/notes/rank03_Camaro.md)、[`#4 Jensen's mole(cule)s`](writeups/notes/rank04_Jensens_molecules.md)、[`#6 Kamil Machalica`](writeups/notes/rank06_Kamil_Machalica.md)、[`#8 DrHB`](writeups/notes/rank08_DrHB.md)、[`#11 ShunkiKyoya`](writeups/notes/rank11_ShunkiKyoya.md)、[`#12 deanodotdotdot`](writeups/notes/rank12_deanodotdotdot.md)、[`#16 24/365`](writeups/notes/rank16_24_365.md)、[`#18 赞美愚者`](writeups/notes/rank18_ZanMeiYuZhe.md)、[`#19/#23/#24 金牌汇总`](writeups/notes/rank19_23_24_Gold_Summary.md)、[`#33/#36/#40/#42/#61/#74 银牌震荡与从头生成精选`](writeups/notes/silver_shakeup_and_denovo_highlights.md)。
- **[`writeups/raw/`](writeups/raw/)** — 19 篇官方 Kaggle Write-up 的**永久离线原文 Markdown** + [`LEADERBOARD_WRITEUPS_INDEX.json`](writeups/LEADERBOARD_WRITEUPS_INDEX.json)（全部 63 条榜单 Write-up 链接索引）。

### 第三层：核心源码与里程碑提交 Notebook（`src/`、`scripts/`、`tests/`、`notebooks/`）
- **`src/`** — 核心算法库（物理先验编码器、`s19_h1p_model.py`、加合物与质谱特征工具）。
- **`scripts/`** — 训练脚本、严格零泄漏验证器（`eval_wave2_nod2_strict_stack.py`、`eval_cv_v3.py`、`strict_0leak_p0_eval.py`）与生产 Notebook 构建器（`build_wave2_nod2_nb.py`、`build_s55_residual_0532_nb.py`、`build_s54_final_0leak_nb.py`）。
- **`tests/`** & **`configs/`** — 单元测试、Fail-Closed 压测脚本、配置文件与环境依赖（`requirements.txt`、`requirements-repro312.txt`）。
- **[`notebooks/`](notebooks/README.md)** — 精选 **13 个里程碑提交 Notebook**（单文件均 `< 1.05 MiB`），涵盖 `S21 v2` (`0.403`)、`S33b` (`0.395`)、`S20a` (`0.394`)、`S54-T2` (`0.393`)、`Clean2` (`0.383`)、`P3 SafePlus` (`0.382`)、`P4/P2/B25` 及 `0.532` 对照锚点。

### 第四层：完整历史研究与对抗审计档案（`history/`）
- 保留 `history/docs/`、`history/artifacts/`、`history/documents/`、`history/wave2_debates/` 共 **116 份原始 Markdown 档案**，全部可在 [`archive/DOCUMENTS_INDEX.md`](archive/DOCUMENTS_INDEX.md) 中按标签与标题一键定位。

---

## 日后快速检索示例（人类 / AI Agent 通用）

```bash
# 按中英双语关键词秒查核心经验卡片
grep -i "合成谱图\|互变异构\|公榜过拟合\|axial-attention\|class3" archive/KNOWLEDGE_CARDS.jsonl

# 查看全期 Private LB 前 10 名提交记录
python3 -c "import csv; rows=list(csv.DictReader(open('archive/SUBMISSION_LEDGER.csv'))); \
  [print(r['private_lb'], r['public_lb'], r['ref'], r['wave'], r['description'][:60]) \
   for r in sorted(rows, key=lambda x: float(x['private_lb']), reverse=True)[:10]]"
```

*说明：~105 GB 原始数据、中间 `.parquet` 与 `.pt` 模型权重已通过 `.gitignore` 严格剔除（权重留存于 Kaggle 私有数据集）；本归档仓体积精简至 ~25 MB，开箱即可完整阅读、检索与复现核心代码。*
