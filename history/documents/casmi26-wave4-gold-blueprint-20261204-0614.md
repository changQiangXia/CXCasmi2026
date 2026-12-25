# CASMI 2026 Wave-4 金牌冲刺蓝图（Antigravity × Codex 联合设计）

- **记录时间**: `2026-12-04 06:14+08`
- **背景状态**:
  - 昨晚 5 发额度全部验真提交并进入 Kaggle Hidden-Test 评分队列（`PENDING`）：
    1. `59313169` — `control-public-0521`（kozykappa 原版对照锚点）
    2. `59315657` — `S1-v2`（Pure-MS2 + Unlocked FRNet + Tail-Lock）
    3. `59315667` — `S2-v2`（5 折 DreaMS-v2 + 门控先验 + 3 家族 Fréchet）
    4. `59319574` — **`S3-v3`**（Super-0521 N1 + 5 折 DreaMS v3+v2 + NP1500 Core + Adduct-SMARTS + 门控先验 + Top-100 救援 + 去重回填，T4 耗时 `34.94s`，回填 76 槽位）
    5. `59319617` — **`S4-v3`**（100% 零生物先验 Pure-MS2 多模态堡垒 + N1 + 5 折 DreaMS v3+v2 + NP1500 Core + Adduct-SMARTS + Top-100 救援 + 去重回填，T4 耗时 `50.39s`，回填 76 槽位）
  - 下一轮 5 发提交额度将于 `2026-12-04 08:00+08`（UTC 零点）开启。
  - 竞争目标：超越公开天花板 `0.521`，跨越金牌线 `#20 = 0.536`，冲击 Top-10 `#10 = 0.541+` / `0.55+`。

---

## 1. Wave-3 定量残差解剖（数据驱动痛点）

对 `Cohort-NP1500`（1,500 真实 MSG-disjoint 天然产物）与 `Cohort B`（120 分子）OOF 残差的系统分析揭示了四大明确提分空间：

1. **质量段两极衰减（`Cohort-NP1500`）**：
   | 质量区间 (Da) | `DreaMS-v3` MRR@25 | `FRNet` MRR@25 | 诊断根因 |
   | :--- | :---: | :---: | :--- |
   | `(0, 250]` 小分子 | **`0.6012`** | `0.7619` | Morgan2/3 激活位过少、小分子拓扑碰撞严重（`-0.16` 短板！） |
   | `(250, 400]` 中分子 | `0.8149` | `0.9180` | 当前主力优势区 |
   | `(400, 550]` 中大分子 | `0.7365` | `0.8690` | 稳健区 |
   | `(550, 800]` 大分子 NP | `0.7375` | `0.7621` | `spectraverse` 等大分子天然产物覆盖不足 |
   | `(800, 2000]` 超大分子 NP | **`0.6695`** | **`0.7241`** | 两大家族同时明显衰减 |
2. **双极性红利与家族强正交**：
   - 双极性（`pos+neg`）分子上 `DreaMS-v3` MRR 达 `0.7898`（较单极性 `0.7313` 高 **`+0.0585 MRR / +7.73% Top-1`**）。
   - `DreaMS-v3` 失手（`MRR < 0.5`, 327 分子）时 `FRNet` 仍有 `0.6591` MRR；`FRNet` 失手（170 分子）时 `DreaMS-v3` 仍有 `0.3969` MRR。
3. **`Cohort B` 剩余 11 个非 Rank-1 错例暴露的机制限制**：
   - 1 例 `Recall = 0`（`holdout_GACDQMDRPRGCTN`，不在 Top-25，纯重排永远得 0 分）；
   - 2 例位于 Rank 14（`holdout_JESZJTCJLJORHV`）与 Rank 24（`holdout_YILKZADAWNUTTB`），被静态 `Tail-Lock(11-25)` 锁死在 Top-10 外。
4. **`train.parquet` 尚有 `122 万` 条零-NIST 干净非 Enveda180 谱图未入模**：
   - 含 `pluskal_ms2`（52.7 万，39% 负离子）、`riken`（34.7 万，植物天然产物）、`gnps`（22.1 万）、`massbank`（10.2 万）、`mona`（9.2 万）、`spectraverse`（5.1 万，中位 m/z 748.5 重天然产物）、`msdial`（4.1 万，42% 负离子）。

---

## 2. Wave-4 四大核心改进方向（按预期 LB ROI 排序）

### P0-1：全池精确质量 `DreaMS-v3` 直检通道（Recall@25 天花板突破器，预期 `+0.005 ~ +0.015`）
- **核心设计**：
  1. 离线合并 `pool_meta.parquet`（710,701）+ `COCONUT` + `LOTUS`，按官方 RDKit `2026.03.3` `metric_key` 严格去重；
  2. 离线用 5 折 `DreaMS-MSAlign v3` 分子塔预计算 `(N_struct, 512)` 归一化 `fp16` 向量库并按精确中性质量排序落盘；
  3. 线上推理对每个测试分子用含二聚体的加合物质量反演 + `np.searchsorted` 在 `±10 ppm` 窗口零耗时切片，一次点积秒检全池精确质量候选（T4 耗时 `< 30s`）；
  4. 新召回 Top-25 候选先进入 **Shadow Pool**，经 `DreaMS-v3 + FRNet + NP1500 Core` 多通道联合验证，仅在非 Class-1 且多通道强共识时注入 Top-25（绝不粗暴覆盖尾部）。
- **硬验证标准（Simulated-Miss Rescue）**：人为从 0.521 短名单删掉真实分子，实测全池直检的 **Rescue Recall@25** 与 **Conditional Rescued MRR**，以及是否直接救回 `Cohort B` 唯一的 Recall=0 分子 `holdout_GACDQMDRPRGCTN`。

### P0-2：上游流水线重排（Pre-ICE/GL Reordering）+ 双共识破锁门控（预期 `+0.004 ~ +0.010`）
- **重排顺序**：
  - 旧顺序：`0.521 overlay → ICE+GL 仅打分旧 Top-25 → DreaMS-v3 + NP1500 Core`
  - **新顺序**：`0.521 base → DreaMS-v3/v4 + 全池精确质量扩展 + NP1500 Core → 生成更高质量的统一 Top-25 → ICE+GL (N1) 在更强 Top-25 同分子式组上裁决 → 最终安全融合 + Class-1 锁 + metric_key 去重回填`。
- **两大外科修复**：
  1. 修复 `rerank_multi` 的 **2-异构体 z-score 退化 Bug**（`N=2` 组改用校准后原始正演分差，不再恒等输出 `±0.707`）；
  2. 将静态 `Tail-Lock(11-25)` 升级为 **Unanimous-Super-Hit 破锁门控**：默认锁定 Rank 11–25（保住 `Sp(6-25) >= 0.985`），仅当 Rank 11–25 候选同时满足 `z_dreams >= 1.8 && z_fr >= 1.5` 时允许破锁晋升 Top-10。

### P1-3：正交新模型家族（攻克 `<250 Da` 小分子、`>550 Da` 大分子与负离子盲区，预期 `+0.005 ~ +0.012`）
1. **`DreaMS-v4-OmniRep`（跨表征正交分子塔，Fail-Fast Fold 0 先行）**：
   - 分子表征升级为 **`Morgan1(512) + Morgan2(2048) + AtomPair(2048) + TopologicalTorsion(2048) + MACCS(167) + 24 维理化/元素/官能团特征`**（专治 `<250 Da` 小分子 `0.6012` 稀疏短板与 `>550 Da` 长程拓扑短板！）+ 两端质量加权采样（`<250 Da` 和 `>550 Da` 权重 `1.5×`）。
   - **Fail-Fast 准入线**：Fold 0 与 `v3` 融合必须在 `Cohort-NP1500` Fold 0 总 MRR 或小/大分子分箱显著超越单 `v3`，否则立刻中止转向 Peak Cross-Attention。
2. **双极性+二聚体 Peak-to-Structure Cross-Attention 精排器（仅打分 Exact-Mass Top-50）**：
   - 面向全极性/大分子天然产物，直接编码原始 MS2 峰序列与候选分子图/指纹交叉注意力，提供完全独立于 `DreaMS` 与正离子 `FRNet` 的第三正交神经家族。

### P2-4：基于今日 5 发真实 Public LB 的动态决策树
设 `s0 = control-0521 (59313169)`，`s1 = S1-v2 (59315657)`，`s2 = S2-v2 (59315667)`，`s3 = S3-v3 (59319574)`，`s4 = S4-v3 (59319617)`：
- **`max(s3, s4) >= s0 + 0.006`**：Wave-3 线上强迁移 → 立刻全速推进 **P0-1 全池直检 + P0-2 Pre-ICE/GL 重排 + P1-3 正交新家族**冲刺 `0.545+`。
- **`s4 > s3` 或 `|s3 - s4| < 0.002`**：纯 MS2 路线胜出且 `S3/S4` 本地高相关（`ρ=0.995`），立刻以 `S4` 为主干 + 正交新家族组合替代 `S3+S4`。
- **`s3 > s4 + 0.003`**：保留 `S3` 进化线主攻 Public，同时保留一支纯 MS2+全池直检进化线作为 Private LB 防抖动堡垒。
- **`max(s1..s4) <= s0 + 0.001`**：冻结短名单纯重排已摸顶，立刻停止重排调参，全部资源砸向 **P0-1 全池精确质量召回 + P1-3 原始峰 Cross-Attention**。

---

## 3. Kill / Avoid 避坑清单
1. 禁止仅靠 `S3` 与 `S4` 同源微调凑最终两发提交（必须具备真正的跨模型家族/跨召回通道多样性）。
2. 禁止粗暴取消 `Tail-Lock` 或把全池 Top-50 直接覆盖进提交（会破坏 `0.99` 尾部校准）。
3. 禁止线上对 71 万结构做实时重模型编码（必须离线预计算分子向量库 + `searchsorted` 精确质量切片，严格守住 `< 6.5h` 运行安全线）。
4. 禁止把 `baseline_rank` 泄漏给新召回候选（召回验证必须走纯零 `baseline_rank` 路径）。

---

## 4. Wave-4 执行进度日志（实时回填）
- `[2026-12-04 06:14+08]` 蓝图持久化完成，并行启动 P0-1（Codex `WO-06`）与 P1-3（`DreaMS-v4-OmniRep` Fold 0）。
- `[2026-12-04 06:30+08]` **P0-1 阶段成果（Codex `WO-06`，4/4 `unittest` PASS）**：
  - 产出全库去重排序表 `data/unified_pool_structures_v1.parquet`（pool_meta + LOTUS/NPAtlas + COCONUT）与 15.2 万 NP `fp16` 向量库 `data/dreams_v3_np_bank_fp16.npz`（141 MB）。
  - **关键定位**：Cohort B 唯一 `Recall=0` 分子 `holdout_GACDQMDRPRGCTN` 因前体漂移 `-24.14 ppm` 被上游 `±10 ppm` 漏检；放宽精确质量救援窗至 `±30 ppm` 后，**0.3ms 直接将其救回至 Rank 3 / 6**！
- `[2026-12-04 06:32+08]` **P1-3 `DreaMS-v4-OmniRep` Fold 0 重大突破（全票晋级 5 折！）**：
  - `OmniRep`（`Morgan1(512) + Morgan2(2048) + AtomPair(2048) + TopologicalTorsion(2048) + MACCS(167) + 24 维理化/元素/SMARTS = 6,847 维`）+ 大小分子（`<250 Da` / `>550 Da`）加权采样：
    - 脚手架隔离 `val_NP`：**`0.7497`（v3 F0）→ `0.8344`（`+0.0847`）**；`val_2k`：**`0.8450` → `0.9025`（`+0.0575`）**；`val_ISO = 0.9671`。
    - 零样本 Cohort B DISJ 单折：`cos_AUC = 0.8960` / `FP_AUC = 0.7178` / `cos_MRR = 0.6322` / `Top-1 = 47.66%`（`+3.73%` vs v3 F0）。
    - **`Cohort-NP1500` 严格 OOF Fold 0**：单折 `v4` 达 **`AUC = 0.9210 / MRR = 0.7919 (+0.0398) / Top-1 = 69.33% (+6.66%)`**；**`0.45*v3 + 0.55*v4` 跨表征融合飙升至 `AUC = 0.9290 / MRR = 0.8103 (+0.0583!!) / Top-1 = 72.33% (+9.66%!!)`**，且 **5/5 质量段全线大涨**（小分子 `(0,250]` `+0.0612`，中分子 `+0.0572`，中大分子 `+0.0759`，大分子 `(550,800]` `+0.0735`！）。
- `[2026-12-04 07:26+08]` **P1-3 `DreaMS-v4-OmniRep` 5 折全部收敛**：
  - Fold 3 单折 `CB_disj AUC = 0.9118 / MRR = 0.6643 / Top-1 = 50.47%`；Fold 4 单折 `val_ISO = 0.9675 / val_NP = 0.8402 / val_2k = 0.9016`。
  - **5 折 `v3 + v4-OmniRep` 跨表征集成**：`Cohort-NP1500`（全部 1,500 天然产物严格 5 折 OOF）达 **`AUC = 0.92066 / MRR = 0.79155 (+0.0310 vs v3) / Top-1 = 69.20% (+3.87%)`**；`Cohort B` 零样本 DISJ 飙升至 **`AUC = 0.94352`**（公开 FPNet 仅 `0.7501`，v2 `0.8663`，v3 `0.9124`）。
- `[2026-12-04 07:35+08]` **Wave-4 双层精排训练与审计完成**（[report.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/wave4-final/report.json)）：
  - **Level-1 `NP1500` Core v4**（1,500 天然产物纯 MS2+物理，零 `baseline_rank` / 零生物先验）：`NP1500` OOF **`AUC = 0.9673 / MRR = 0.87979 / Top-1 = 81.73%`**；**`Cohort B` 100% 跨领域零样本达 `AUC_disj = 0.9696 / MRR_disj = 0.80316 (+0.0318 vs v3!) / Top-1 = 71.03% (+5.61%!)`**。
  - **`S5-v4`（Super-0521 + Pre-ICE/GL 759k 直检 + N1 + 15 折 DreaMS + L1 v4 + 门控先验）**：Cohort B ALL **`0.94150 (+0.02520)`**、DISJ **`0.94374 (+0.01869)`**、**`+6 / -0`**（零劣化）、`R1_drops = 0`、`Sp(6-25) = 0.9904`、**`MS2_attrib = +0.0522`**（历史最高）。
  - **`S6-v4`（100% 零生物先验 Pure-MS2 + Pre-ICE/GL 759k 直检 + N1 + 15 折 DreaMS + L1 v4）**：Cohort B ALL **`0.93733 (+0.02103)`**、DISJ **`0.93906 (+0.01402)`**、**`+5 / -0`**（零劣化）、`R1_drops = 0`、`Sp(6-25) = 0.9901`、`MS2_attrib = +0.0396`。
- `[2026-12-04 07:44+08]` **75.9 万全池 `DreaMS-v4-OmniRep` 精确质量向量库与打包全套通过**：
  - 全池向量库 `data/dreams_v4_pool_bank_fp16.npz`（`759,011` 唯一结构 × 512 维 `fp16`，`804 MB`，100.0% 覆盖 `Cohort-NP1500`）编码完成。
  - 统一私有数据集 `kaggle_datasets/casmi26-strong-candidates-v4/`（85 文件 / `1,710.56 MB`，85/85 SHA256 校验通过）与两支 `< 1 MB` notebook（`S5-v4` `890.6 KB`、`S6-v4` `885.8 KB`）打包完成，**8/8 Wave-4 端到端测试（含真实 Pre-ICE/GL 759k Cell 36 + Wave-4 Final Cell 38 执行）一次性 `PASS`**！本地已 100% 就绪，待昨晚 5 发 Public LB 出分并经用户确认后一键上传推送。

## 8. 线上 Public LB 实测追踪（2026-12-04 11:20+08）

- **当前排名**：Team `CHEN Xiang` = **`0.524`**，排名 **`#59 / 6,722`（Top `0.88%`，稳居银牌区）**。
- **榜单水位（6,722 支队伍）**：`#1 = 0.573` | `#2 = 0.570` | `#3 = 0.557` | `#10 = 0.543` | **金牌线 `#23 = 0.535`** | `#50 = 0.526` | 公开 `0.521` 拥挤带 `#111~#327`（217 队）| 银牌线 `#336 = 0.520`。
- **昨晚 5 发状态**：
  - `59313169` (`control-public-0521` verbatim)：`COMPLETE` -> **`0.521`**（精确复现对照锚点）。
  - `59315657` (`S1-v2` Pure-MS2 Unlocked-FRNet + Top10-Fréchet + TailLock(11-25) + T5-Analog，基于 `0.517` 底座、无 Bio/无 N1/无 DreaMS)：`COMPLETE` -> **`0.523`**（`+0.006 vs 0.517`，`+0.002 vs 0.521`）。
  - `59315667` (`S2-v2` 5f-`DreaMS-v2` + Gated-BioPrior + 3Fam-Fréchet + TailLock(11-25) + T5-Analog，基于 `0.517` 底座、无 N1)：`COMPLETE` -> **`0.524`**（`+0.007 vs 0.517`，`+0.003 vs 0.521`）。
  - `59319574` (`S3-v3` Super-0521(`N1`) + 5f-`DreaMS-v3` + 5f-`DreaMS-v2` + `NP1500-L1` + GatedBio + Top100-Rescue + Dedup)：`PENDING`（`06:07+08` 提交，运行约 5h13m）。
  - `59319617` (`S4-v3` Pure-MS2 Fortress(`N1`, ZeroBio) + 5f-`DreaMS-v3` + 5f-`DreaMS-v2` + `NP1500-L1` + Top100-Rescue + Dedup)：`PENDING`（`06:09+08` 提交，运行约 5h11m）。

