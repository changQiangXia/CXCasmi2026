# Enveda CASMI 2026 — Wave-6+ Antigravity × Codex 深度共识与持久化战略文档

> **生成时间**: `2026-12-05 03:18+08`（距离今日 5 次提交配额 `08:00+08` 刷新剩 ~4.7 小时；距离终榜截止 `2026-12-14 23:59 UTC` 剩 9 天）
> **协作角色**: Antigravity（公开区增量拉取、Skills 检索、本地严格 OOF/消融实证与工程执行）× Codex `v0.153.4`（两轮独立审阅、严苛反证与风险裁决）
> **合规红线**: 100% 遵守 2026-12-04 Host Ruling `#750330`（`CC-BY-NC` 公开数据完全合法，**严格 0% NIST**，严格排除 `extlib-gnps-full` 98.5% 合成库陷阱，0% eval/identity 泄漏）。

---

## 一、最新战局、公开区增量（2026-12-05 03:14+08）与 Skills 审计结论

### 1.1 当前线上与本地硬资产
- **当前已出分 LB 最佳**: `0.524`（`S2-v2`，Rank `#59 / 6,722`，银牌区；金牌 `#23 = 0.535`，Top-10 `= 0.543`，`#1 = 0.573`）。
- **线上评分中**:
  - `S7-v5 Pure-MS2 Fortress` (`ref: 59357735`) & `S8-v5 Hybrid 0.07 Bio` (`ref: 59357761`)：预计 `~06:25+08` 出分。
  - `S9-v6 Recall-Omni` (`intoxicatinglips/casmi26-s9-v6-recall-omni-pure-ms2` v2)：已完成 Kaggle 运行，待验回执提交 Slot `#3/5`。
- **Wave-6 数据与模型跃迁**:
  - **2.54M 干净真实谱图库** (`data/wave5_165m/` + `data/wave6_extra_real/`): `+894,168` 条全新真实实验谱（`788,714` 条 `train.parquet` 未利用真实 NP 谱 + `105,454` 条 `MassBank Harmonized` 真实谱，含 **`201,131` 条负离子谱**、`38,043` 个全新分子，`leakage_eval_ban_overlap = 0`, `nist_rows = 0`）。
  - **`RawPeak-FLARE-v2-Large`（7.32M 参数，24-NL `Δm/z` Pairwise Attention Bias + FiLM 域解耦 + 65/20/15 防漂移采样 + EMA）Fold 0 突破**:
    - `timsTOF-2000` 严格 OOF：`wMRR = 0.86867`（Ep 14 `0.87398`，`pos=0.8567, dual=0.9500, neg=0.7843, AUC=0.9707`），**单折超越 `FLARE-v1 F0` `+0.03594`**，且单折即反超整个 Wave-5 六通道 20 模型集成（`0.85342`）！
    - `NP1500`：`MRR = 0.83467, AUC = 0.9435`（超 `FLARE-v1 F0` `+0.0174`）。
    - **未触碰 `Cohort B DISJ` 单折零样本 Pure-FP32**：原始 `first k=8` 为 `0.66519 / Top-1 = 49.53%`，升级 **`ce_strat k=8` 后暴涨至 `0.67501 (+0.00982) / Top-1 = 51.40% (+1.87%)`**（单折 100% 零 DreaMS 干翻 10 折 `DreaMS v3+v4` 的 `0.66664 / 49.53%`！）。
    - 正交度：`Spearman ρ vs DreaMS v3+v4 = 0.5935`（强正交）；`ρ vs FLARE-v1 = 0.9095`（强共线，须防重复计分）。

### 1.2 最新公开区增量审计（截至 `2026-12-05 03:14+08`）
- **讨论区（`discussions.db` API 实刷 `0 new / 20 updated`）**：无新增主办方规则；核心社区警示再次确证：
  - `#764763`（验证集泄漏 query class 导致 bio-prior/popularity 过拟合公榜、私榜反转）；
  - `#764804`（随机划分泄漏 47%，必须按分子 identity/scaffold 严格切分）；
  - `#762779`（identity-disjoint CV 下 45% 的公开区后处理微调均为噪声）。
- **2 小时前新出公开 Notebook 拆解**:
  - `casmi26-v219-verbatim`、`as355-0-65`、`safe-isomer-fusion-leader-locked`：全部仍停留在 `0.517` 旧主干上微调 `FUSE_KEEP1=True` 和 `ICE/GL` 标量权重（`0.5 -> 0.65 -> 0.75`），**零新神经模型**。
  - `casmi26-exp427-acr2k5-hcov-ppm10`（`adityaraj0612`）新增 4 项机制：
    1. **`ACR`（Analog Candidate Rescue）**：利用 `_analog_overlay` 生成的单步生物转化类似物 `analog_cands.json['structures'][:5]`（专为**不在 PubChem 中的 Class-3 分子**设计！），过滤 `ppm <= 10.0 & direct < 0.80`。公开版用弱 LightGBM 盲插 Slot 2；**我们的升级版**：把 `ACR` 仅作候选池并集，交由 **`FLARE-v2 + DreaMS-v5/v6` 双正交神经精排**（绝不盲插，绝不给 Class-3 强加正先验分！）。
    2. **`FCLC`（Forward Consensus Leader Correction）**：公开区因缺强 MS2 主模型被迫锁 Rank 1（`FUSE_KEEP1=True`），仅在 `ICE+GL` 一致超 margin 时解锁。**我方本地实证（Cohort B DISJ）**：`keep1_locked = 0.92695 / Top-1 = 88.79%` vs 我方 6 通道正交集成 **`free_flip = 0.95031 (+0.02336) / Top-1 = 93.46% (+4.67%)`**（`6/6` Rank-1 翻转全对！）。结论：**默认保持 Rank-1 自由翻转（P0）**，绝不盲从公开区硬锁！
    3. **`HCOV`**：GLACIER 优先用真实 `[M+H]+` 谱，缺失时才退回 proxy adduct。
    4. **`SDR`（Scorer Disagreement Reranking）**：公开区对 Rank 2–25 做手工分歧微调，只可作诊断特征，绝不进入最终融合。

### 1.3 `kaggle-score-climb` 264 场经验库迁移清单
- **`czii-cryo-et#561510-04`（@christofhenkel｜严 11）**：**Rank Matching** — 不同折/不同模型先做 query 内分位/秩对齐再融合，消除尺度错位（直接进 `S10-v6`！）。
- **`open-problems-multimodal`（3/3 奖牌共识）**：① 公榜第 1 名私榜被洗，必须用 identity/domain-disjoint CV 选型，LB 只确认不选参；② 真正的多样性来自 **表示 + 损失 + 架构**，而非同族标量堆砌。
- **`otto-recommender-system#383013-02`（@cdeotte｜严 4）**：候选池 `20 -> 50` + 多源共现（source co-occurrence）特征。
- **`eedi-mining-misconceptions#551402-01`（@conjuring92｜严 2）**：正交检索器动态阈值入池 + 强 Cross-Encoder 精排。
- **`icecube#402888-05`（@dipamc77）**：欠拟合模型优先做 Scaling（`FLARE-v2-Large` `+0.036` 完美验证！）。

---

## 二、两轮辩论后的锁定共识表（Wave-6+ 执行铁律）

| 优先级 | 模块 | 锁定决策 | 必须通过的验证门控 | 失败回退 |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | 验证与防过拟合 | 坚持 identity/domain-disjoint CV 选型，LB 只确认不调参；**Stage-B 永久冻结 `base=0.42, fr=0.10, w_omni=0.48`**（严禁再在 `N=120` 上扩网格！） | 所有比较严格 identity 分离 | 丢弃改动 |
| **P0** | 多谱采样 | 全链路升级 **`ce_strat k=8`**（按 `(ce_ev, -n_peaks)` 跨低/中/高碰撞能分层取 8 条谱，零额外算力实证 **`+0.00982 MRR / +1.87% Top-1`**） | OOF 与 CB-DISJ 复现正向收益 | 回退原采样 |
| **P0** | `05:23` 30 分钟 GPU 窗口 | **一致选定方案 B1：`DreaMS-v5 -> DreaMS-v6 (2.54M)` Warm-Start 难负样本微调**（3.5 min 提 894k 干净真实谱 DreaMS 特征 + 25 min 5 折微调，65/20/15 防漂移 + `ce_strat`，强攻 `ρ=0.59` 第二正交支柱！） | 5/5 折无 NaN；>=4/5 折不退化；总体 paired MRR>0；S10 同池不降 | 原子回退旧 `DreaMS-v5` |
| **P0** | Stage-A 融合与共线性治理 | **Per-fold query-level rank/quantile normalization 后再 5 折集成**；显式对比 `FLARE-v2 替换 v1`（6 通道）vs 约束 `v2+v1`（7 通道），杜绝 `ρ=0.91` 重复计分 | 严格 timsTOF-2000 嵌套 OOF + CB-DISJ 零样本双检 | 择优冻结 |
| **P1** | Rank-1 策略 | **保持 P0 自由翻转**（本地实证 `+0.02336` 碾压公开区硬锁）；仅作为后续 Day 2 P2 消融验证嵌套校准软守卫 | 嵌套 OOF `ΔMRR >= +0.003` & identity bootstrap CI>0 | 保留自由翻转 |
| **P1** | 召回救援（`S11` 探索臂） | 在 `S11` 升级为 **source-stratified 均衡配额 + `ACR` (`analog_cands['structures'][:5]`, `ppm<=10, direct<0.80`) 并入候选池 + `FLARE-v2 + DreaMS-v5/v6` 双正交神经验证**（绝不盲插 Slot 2，绝不给 Class-3 加先验分！） | 召回与最终 MRR 双门正收益 + Class-1 100% 锁定 | 保持无 ACR 的 `S10` |
| **P2** | `TimSTOF-SpecGen`（前向生成式） | 暂移至 Day 2（Dec 6–10），升级为 **高分辨 `0.25-Da` 多尺度 + 同分子式 Hard-Negative Listwise Ranking Loss**，不做 30 分钟仓促 1-Da 版 | 真正低错误相关性 + OOF 净增量 | 不合入主线 |

---

## 三、今日 `06:25+08` 看到 Wave-5 (`S7` vs `S8`) 线上真分后的 `S10/S11` 决策树

观测三组硬信号：`FLARE-v2` 5 折一致性、`d87 = S8 - S7`（`<0.002` 视为平手）、`S9` 状态：
1. **先审 `FLARE-v2` 5 折稳定性**：若 F1–F4 稳定复现大涨，进入 `S10` 主力；若个别折异常，先排查再定仓位。
2. **决定 Bio 路线（防私榜反转）**：
   - 若 `S7 >= S8 - 0.002`（打平或纯 MS2 胜）：**`S10-v6` 坚决采用 100% Pure-MS2**（零流行度反转风险！），`S11-v6` 用单变量高上限杠杆（`S10` 核心 + 升级版双正交召回 / `ACR` 神经验证，或仅当 `S8` 略优时试 0.07 Bio 对冲）。
   - 若 `S8 > S7 + 0.002`（Hybrid 显著胜）：`S10-v6` 采用 0.07 MS2-gated Bio（保持门控值不变，绝不按单点 LB 重调），`S11-v6` 用 100% Pure-MS2 做私榜反转保险对冲！
3. **差异化铁律**：`S10` = **高期望稳健主力**（成熟已验证证据：`FLARE-v2 5f + ce_strat + B1 DreaMS-v6(若过门) + per-fold rank matching + 冻结 Stage-B`）；`S11` = **单变量高上限挑战者**（只改 1 个高杠杆变量，绝不交两个 0.99 相关的雷同提交！）。`06:45+08` 前推送，留足 >45 分钟安全垫于 `08:00+08` 前稳稳交完 Slot `#4/5` 与 `#5/5`。

---

## 四、Dec 6–14（剩余 9 天）冲金牌保底 -> 冲 Top-10 路线图

| 日期 | 核心战役 | 硬 Go/No-Go 标准 |
| :--- | :--- | :--- |
| **12/6** | 完整 `B1 DreaMS-v6 (2.54M)` 精调收敛 + `ACR` 双神经验证 vs 盲插消融 + 完整 `ce_strat` 跨模型推广 | 锁定 Gold 地板（目标 `0.535+`） |
| **12/7** | 嵌套 identity-disjoint 校准 Rank-1 软守卫（P2）与不同极性/碰撞能分层校准 | 仅当 `ΔMRR >= +0.003` 且 CI>0 保留 |
| **12/8** | 候选池 `25 -> 50` + 多源共现特征（`@cdeotte`）+ 轻量 Listwise Reranker（冻结神经表征 + 源频次/质量特征） | 重排后 MRR 与 Top-1 双不退化 |
| **12/9–10** | **第三正交范式突破**：高分辨 `0.25-Da` + Hard-Neg Listwise `TimSTOF-SpecGen` 或 3D/子结构异构大模型（`open-problems` 表示+损失+架构真多样性） | 与 `FLARE-v2` / `DreaMS-v6` 错误相关性低且 OOF 净增 |
| **12/11–12** | 全模型全折 Rank Fusion、域/极性/加合物/Class-3 压力测试、`HCOV` 全链路校验 | 任何关键子群崩溃即降级 |
| **12/13–14** | 冻结代码与阈值，严格按 identity-disjoint CV 选择最终 2 发私榜提交（1 发 Pure-MS2 Fortress + 1 发最稳正交集成） | 绝不交无 CV 证据的临阵魔改 |
