# Enveda CASMI 2026 — 已出分模型深度联合调研：规律、启发、教训与 `S17-v10` 安全裁决

> **调研时间**: `2026-12-06 18:35+08`
> **联合执行**: Antigravity (Claude) × Codex `v0.153.4`（三线只读法医审计，累计 `940,225` tokens；Codex 主线程在汇总收尾阶段遇 DeepSeek `402 Insufficient Balance` 中断，其全部子审计结论与 `47,298` 行取证日志已无损提取并完成二次核验）
> **数据覆盖与边界声明**:
> 1. **我方全部 22 次 Kaggle 提交**（`21` 次 `COMPLETE` 覆盖 `0.447–0.526`，含刚刚出分的 **`S16b = 0.503`**；`1` 次 `PENDING` 为 `S16c2`）：[our_kaggle_submissions_live.csv](file:///root/autodl-tmp/enveda-casmi-2026/experiments/scored_postmortem_20261206/our_kaggle_submissions_live.csv)
> 2. **公开区 1,071 版演进链**（`dariushafshar` 数据集截至 `2026-11-26`，最高 `0.509`，含 `411` 条人工核验单步改动、`68` 组同码重跑、`23` 组跨底座迁移）：[versions.csv](file:///root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/dariushafshar_casmi26-notebook-chain-changes-and-scores/versions.csv)
> 3. **12 月 1–6 日公开前沿里程碑**（`0.509 → 0.517 → 0.521 → 0.522 → 0.524 → 0.526`，取自 Dec-6 公开区源码与 `jnliang 0.526` 全量解码源码）：[cell36_decoded.py](file:///root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/jnliang_0526_deep_study/cell36/cell36_decoded.py)
> 4. **本地验证校准档案**：[shadow_lb_calibration_v1.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/shadow-lb-calibration-v1/shadow_lb_calibration_v1.json)、[shadow_lb_calibration_v2.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/shadow-lb-calibration-v2/shadow_lb_calibration_v2.json)、[codex_s16_gate_audit.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/bet1-np250-top100/codex_s16_gate_audit.json)、[vt0_fair_350_fiora_report.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/vt0_fair_350_fiora_report.json)
> 5. **冻结纪律**: 当前保持**绝对提交冻结**，零代码改动、零 Kaggle 提交。

---

## 核心执行裁决（Executive Verdict）

1. **重大实时警报 — `S16b` 已出分 `0.503`**：在 `S15c (0.521)` 基础上仅启用 Socket 1（PubChem Top-100 Dual-FIORA `w=0.08/0.08`），**公榜再暴跌 `-0.018`（相对 `S12b = 0.526` 累计暴跌 `-0.023`）**，比 `S16a (0.510, -0.011)` 更惨。结合 `rerun_groups.csv` 中 `64/68 (94.1%)` 同码零方差的确定性结论，这绝非噪声，而是 `~2.4–3.0` 个 Rank-1 分子级别的结构性损伤。
2. **对已绿灯 smoke 的 `S17-v10 v5` 的联合裁决：`NOT GO` → `SPLIT-ABLATE + 锁 PubChem Rank-1`**：Claude 与 Codex 独立审计完全一致——**禁止原样提交 `S17-v10 v5`**。原因：`S17-v10 v5` 捆绑了 3 项独立改动（`long+v80` + `pc_runner D2` + `Cell 40 DreamsNX`），其 Cell 40 `DreamsNX` 在 smoke 上复现了与 `S16b` 完全相同的 **`n_changed_r1 = 3/12 (25%)`** 无保护 PubChem Rank-1 篡改（`n_r1_protected_rel150 = 0`，未保护 `S>6 & pop>=5` 晋升），且在密封锁盒 `LOCKBOX_sealed20` 上 `DreamsNX` 相对 `Prod+0.50D2` 的净增益为 **`-0.00304` (`fp_only`) / `+0.00093` (`v10_prior`, `P=0.637`)**，不值承担高风险。
3. **贯穿我方 21 次出分 + 公开 1,071 版的最硬铁律**：**Rank-1 极端不对称律**、**上游真表征/正演胜过后置分数魔改律**、**MaxEnt 加权制造 CV-LB 符号倒挂律**，以及我们自己在 Wave 9 犯下的 **“自审俘获（Self-Audit Capture）”制度性教训**。

---

## 一、我方 21 次已出分提交全景账本（按时间序）

| Ref | 日期 (UTC) | 模型 / 方案 | Public LB | 相对锚点 Δ | 是否动 R1 / 改候选集 | 核心归因 |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| `59271557` | 12-02 | Verified `V66AG` 复现基线 | `0.517` | 锚点 | 否 | 基准底座 |
| `59271765` | 12-02 | `rank5` pre-VT head preservation（本地 `+0.01159`） | `0.510` | `-0.007` | **是**（动 VT 头 5） | 首次 CV-LB 倒挂 |
| `59272887` | 12-02 | `rank5` + neutral-loss tail rerank | `0.510` | `-0.007` | **是**（继承 `rank5`） | Tail 零效，头伤仍在 |
| `59274025` | 12-02 | `rank5` + Engine-2 GBM depth 7 | `0.502` | `-0.015` | **是**（改 E2 + 头 5） | 过拟合 depth 7 再跌 `-0.008` |
| `59275299` | 12-02 | `rank5` + both Engine-2 GBM depth 7 | `0.503` | `-0.014` | **是**（改 E2 + 头 5） | 同上 |
| `59313169` | 12-03 | Public `0.521` AS355 (`kozykappa` 原版) | `0.521` | `+0.004` | **否**（公开设计 `FUSE_KEEP1=True`） | 公开强锚验证 |
| `59315657` | 12-03 | **`S1-v2`** Pure-MS2 + TailLock(11-25) | **`0.523`** | **`+0.006`** | **否**（`r1_chg=0`, `exact_set=True`） | 最干净 Pure-MS2 底座 |
| `59315667` | 12-03 | **`S2-v2`** 5f-DreaMS-v2 + 3Fam-Frechet + TailLock | **`0.524`** | **`+0.007`** | **否**（`r1_chg=0`, `exact_set=True`） | 新高锚点 |
| `59319617` | 12-03 | `S4-v3` Pure-MS2 + Top100-Rescue + Dedup | `0.514` | `-0.009` vs S1 | **是**（`exact_set=False`, R1 放开） | 破坏候选集 + R1 伤 |
| `59319574` | 12-03 | `S3-v3` `S4-v3` + GatedBio | `0.507` | `-0.017` vs S2 | **是**（同上 + Bio） | Bio 第 1 次实证 `-0.007` |
| `59357735` | 12-04 | `S7-v5` Stage-B (`w_omni=0.48, ice_gl=0`) | `0.469` | `-0.054` vs S1 | **是**（Stage-B 击穿 R1） | `1/(rk+1)` + 弃 ICE/GL |
| `59357761` | 12-04 | `S8-v5` `S7-v5` + `0.07` Bio | `0.464` | `-0.060` vs S2 | **是**（同上 + Bio） | Bio 第 2 次实证 `-0.005` |
| `59359907` | 12-04 | `S9-v6` Recall-Omni (`+25` 无 PPM + `two-isomer tanh`) | `0.447` | `-0.076` vs S1 | **是**（R1 崩 + 候选集污染） | 最惨双杀崩溃 |
| `59364852` | 12-04 | `S10-v6` FLARE-v2-Large（同破损 Stage-B） | `0.483` | `-0.040` vs S1 | **是**（同破损 Stage-B） | 本地 `+0.00993` 实崩 |
| `59365915` | 12-04 | `S11-v6` FLARE-v2-Large + ACR（同破损 Stage-B） | `0.493` | `-0.030` vs S1 | **是**（同破损 Stage-B） | 同上 |
| `59377946` | 12-05 | **`S12b`** (`S2-v2` + `FLARE-v1/v2` 有界残差 R2–10) | **`0.526`** | **`+0.002` vs S2** | **否**（`r1_chg=0`, `tail=0`, `disp<=2`） | **当前最佳实证冠军** |
| `59378053` | 12-05 | `S13b` (`mizero 0.522` + `FR+FLARE` 有界残差) | `0.522` | `+0.000` vs 522 | **否**（`r1_chg=0`, `tail=0`） | 零伤害守平 |
| `59400907` | 12-05 | `S14c` (`S1-v2 0.523` + `FLARE` 有界残差) | `0.523` | `+0.000` vs S1 | **否**（`r1_chg=0`, `tail=0`） | 纯 MS2 零伤害守平 |
| `59409567` | 12-05 | **`S15c`** (`S12b` + FIORA-OS + **Y2 R1 Gate**) | `0.521` | **`-0.005` vs S12b** | **是**（破 `KEEP1`） | 首次破 `KEEP1` 即跌 |
| `59415078` | 12-06 | **`S16a`** (`S15c` + Socket 2 VT Dual-FIORA `0.35/0.35`) | `0.510` | **`-0.011` vs S15c** | **是**（VT `r1_chg=3/12`, `top4=11/12`） | 负胜率模型强翻 VT R1 |
| `59416844` | 12-06 | **`S16b`** (`S15c` + Socket 1 PC Top-100 Dual-FIORA `0.08/0.08`) | `0.503` | **`-0.018` vs S15c** | **是**（PC `r1_chg=3/12`, `ext=34` + 时耗风险） | **PubChem R1/ICE/时耗三重失血** |
| `59418772` | 12-06 | `S16c2` (Socket 1 + Socket 2 组合) | `PENDING` | — | **是**（双重重叠） | 预期亦将显著低于 `0.521` |

> **统计严谨性校准（Codex 独立纠偏）**：
> 我们的 3 个本地带完整 receipt 的创新高提交（`S1-v2=0.523`、`S2-v2=0.524`、`S12b=0.526`）全部满足 `rank1_changed == 0` 且 `exact_candidate_set_preserved == True`（`AS355=0.521` 为公开设计 `FUSE_KEEP1=True`，无我方局部 receipt）；反观我方所有 `14` 次跌幅 `<= -0.005` 的提交，**100%（14/14）全部打破了 Rank-1 锁定或破坏了候选集/上游晋升门控**。

---

## 二、法医级根因拆解：Wave 8–9 单调崩盘（`0.526 → 0.521 → 0.510 → 0.503`）

### 1. 为什么 `S15c (-0.005)`、`S16a (-0.011)`、`S16b (-0.018)` 连续三次全线失血？

1. **`S15c (0.526 → 0.521, -0.005)`**：核心变化是启用 `enable_r1_y2=True` 打破了 `S12b` 的 `KEEP1` 铁律。`FLARE-v1`、`FLARE-v2` 与 `FIORA-OS` 虽属两类模型，但在硬近异构体上依然共享峰匹配误差（`flare2_fiora_spearman = 0.71`），且 `Y2` 门控仅需三者在 Top-25 z-score 上超过 `0.30 SD` 即可掀翻原 Rank-1，单翻错 1 个 Rank-1 分子即扣 `~0.0076`（相当于把 `S12b` 在 R2–10 辛辛苦苦攒下的 `+0.002` 全部吞噬并倒亏 `-0.005`）。
2. **`S16a (0.521 → 0.510, -0.011)`**：
   - **铁证 1（本地公平基准早已亮红灯）**：在我们后续补跑的公平基线 [vt0_fair_350_fiora_report.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/vt0_fair_350_fiora_report.json)（`Fair_VT0_Base = Prod A+B+f0 + lp`, `N=350`）上，`S16a Dual-FIORA (0.35/0.35)` 的真实表现是 **`delta = -0.00033`（`95% CI = [-0.0194, +0.0195]`，`P(Δ>0) = 0.484`，`35 胜 / 74 负`，胜率仅 `32.1%`！）**，其中 `pc0 = -0.00120`（`18W / 42L`）、`rr8 = -0.00080`（`27W / 50L`）。
   - **铁证 2（直接强翻 VT Rank-1）**：[000-wave9-vt-receipt.json](file:///root/autodl-tmp/enveda-casmi-2026/remote_outputs/s16a_v1/000-wave9-vt-receipt.json) 显示 `n_vt_active = 12/12`、`n_top4_changed = 11/12`、**`n_rank1_changed = 3/12 (25%)`**！用一个胜率仅 `32.1%` 的模型去强翻 `25%` 的 VT Rank-1，掉 `-0.011` 完全符合数学期望。
3. **`S16b (0.521 → 0.503, -0.018)` — 三重叠加损伤**：
   - **铁证 1（零真实外援入顶，100% 破坏旧 Top-25 内部领跑者）**：[000-wave9-pubchem-receipt.json](file:///root/autodl-tmp/enveda-casmi-2026/remote_outputs/s16b_v1/000-wave9-pubchem-receipt.json) 记录 `n_rescued_top25_cands = 34`，但 **`n_rescued_top5_mols = 0` 且 `n_rescued_top1_mols = 0`！** 也就是说，扩展 Top-100 池里**没有任何一个外援进入 Top-5 或 Rank-1**；那 `n_changed_top1 = 3/12 (25%)` 和 `n_changed_top5 = 10/12 (83%)` 全部是 FIORA 把原本由 `zf + 0.15*pop` 排出的 PubChem Top-25 内部领跑者 `pc[0]` 掀翻了！
   - **铁证 2（`pc_fz` 与 `promotion_evidence['S']` 语义撕裂 + `ICE+GL` 污染）**：[wave9_pubchem_dual_fiora.py](file:///root/autodl-tmp/enveda-casmi-2026/src/wave9_pubchem_dual_fiora.py#L266-L287) 将 `sc_new = old_sc + 0.08*(RawFr/0.15) + 0.08*(RawTm/0.15)`（最大正向偏置 `+1.067`）直接写回 `p['pc_fz']`，但随后：
     - Frozen Cell 41 用 `z(p['pc_fz']) + 1.0*z(ice) + 1.0*z(gl)` 重排 PubChem 列表，FIORA 噪声直接稀释了 `zf + 0.15*pop` 在 `ICE+GL` 中的权重；
     - Frozen Cell 43 的 `candidate_promotion_evidence(p)` 查的却是旧 `promotion_evidence[pc_keys[0]]['S']` 和 `pop`：换掉 `pc[0]` 会同时造成**误取消原本达标（`S>6 & pop>=5`）的真分子晋升**，以及**把 FIORA 误推的新 leader 晋升到全局 Rank-1**！
   - **铁证 3（`RealPop` 早已无正边际 + 隐藏运行时长级联风险）**：
     - [codex_s16_gate_audit.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/bet1-np250-top100/codex_s16_gate_audit.json) 中，带真实流行度的 `RealPop | S16b Full100` 仅 **`+0.0019`（`95% CI = [-0.0143, +0.0178]`，`P = 0.598`，`3/5` folds）**，`RealPop Tail10-25` 更是 **`-0.0001`（`0/5` folds，`P = 0.000`）**。
     - **时耗级联隐患**：`S16b` 在 Cell 40 用 `num_workers=1` 对每分子 100 候选做 Dual-FIORA，12 个 smoke 分子耗时 **`74.75s`（`6.23s/mol`，CPU 构图 `38.81s`）**；按隐藏集 `250–400` 个非库命中分子线性外推，在 Frozen Cell 40 即额外增加 **`+26 至 +41.5 分钟`**，直接压迫下游硬时间卫士（`ANALOG_MAX_HOURS = 6.5h`、`TIME_GUARD_HOURS = 7.5h`、`N1C_DL1_SESSION_S = 8.2h`、`FR325_SESSION_S = 8.2h`）。虽无隐藏运行日志故不可断言一定触发跳过，但 `S16b` 确已完整出分（未撞 9h 硬杀），而给 6.5h analog 护栏凭空加 30–40 分钟属于无补偿结构风险。
   - **关于 `Cold-Decoy Seed-42` 的准确归因（Codex 纠偏）**：`Cold-Decoy Seed-42` 并非“单纯过拟合”——它在单模评测中去除了 fold-0 诱饵泄漏后依然有效（`P_HARD +0.0377`、`P_2K +0.0205`）；真正失败的是 **Gate 2（与强底座融合无正增量）** 以及 FIORA 协变量硬编码 `"instrument": "HCD"`（且微调仅在 Enveda-180 `105,043` 分子 / `324,158` 谱、其中负离子仅 `75,389` 条上完成，无法解决异域天然产物 + 强流行度底座下的排序冲突）。

### 2. 最痛的制度性教训：Wave 9 的「自审俘获（Self-Audit Capture）」

- `2026-12-05` 的 [casmi26-postmortem-and-9day-master-plan-20261205-1115.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-postmortem-and-9day-master-plan-20261205-1115.md) 已经白纸黑字立下铁律：`rank1_changed == 0`。
- 但仅仅 24 小时后的 [casmi26-codex-s16-signoff-20261206.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-s16-signoff-20261206.md)，我们自己放松了门控标准：
  - 看到 `S16b` 在合成的 **`TruthPop0`（把真实分子流行度人为归零）** 上暴涨 `+0.0709`，却无视了 **`RealPop` 仅 `+0.0019`、CI 下界深达 `-0.0143`、`Tail10-25` 为 `0/5` 折全负**；
  - 看到 `S16a` 在 smoke 中改动了 `3/12` Rank-1 和 `11/12` Top-4，却把它美化成 *"a nonzero but sensible number of rank changes"*。
- **核心教训**：**永远不得在事后挑选对你有利的评测切片（如 `TruthPop0` / `PureMS2`）去覆盖真实部署分布（`RealPop` + 全流程底座）上的红灯！**

---

## 三、`S17-v10 v5` 紧急安全对照审计（对比 `S16b = 0.503`）

| 审计维度 | `S16b`（实测 `0.503, -0.018`） | `S17-v10 v5`（绿灯 smoke，**未提交**） | 风险裁决 |
| :--- | :--- | :--- | :--- |
| 底座 | `S15c (0.521)`（含破损 Y2 R1 门控） | `S12b (0.526)`（纯 `KEEP1`） | ✅ `S17` 底座干净得多 |
| Cell 40 运行时耗 | `74.75s / 12 mol`（`+26–42 min` 隐藏风险） | `4.34s / 12 mol`（D2 `11.89s`，零额外 DreaMS 前向） | ✅ `S17` 无超时风险 |
| `pc_fz` 尺度/先验 | 粗暴加 `+0.533*(RawFr+RawTm)`，破坏方差比 | 精确方差匹配 `variance_matched_blend`，保先验方差比 | ✅ `S17` 数学更干净 |
| **Cell 40 改写 `pc[0]`（PubChem R1）** | **`n_changed_top1 = 3/12 (25%)`** | **`n_changed_r1 = 3/12 (25%)`**, **`n_r1_protected_rel150 = 0`** | 🔴 **高度同源高危！`keep_rel150_r1` 根本不保护 `S>6 & pop>=5` 晋升！** |
| **外援注入 `ext_pc`** | `34` 个注入 Top-25 | **`43` 个注入 Top-25** | 🟡 在 `ICE+GL` 前大改候选集 |
| **改动解耦度** | 单一 Socket 1（尚且能清晰归因 `-0.018`） | **3 项捆绑**（`long+v80` + `pc_runner D2` + `Cell 40 DNX`） | 🔴 **违反单因素归因原则** |
| **密封锁盒真实边际** | `RealPop +0.0019 (CI -0.0143..+0.0178)` | **`long+v80`**: Val1000 **`+0.07757` (`237W/59L, P=1.000`)**<br>**`Prod+0.50D2 (no DNX)`**: LOCKBOX `fp_only` **`+0.07251 (P=1.000)`**, `v10_prior` `0.00000`<br>**`+VM(0.35) DNX` 边际**: LOCKBOX `fp_only` **`-0.00304 (P=0.470)`**, `v10_prior` `+0.00093 (P=0.637)` | 🔴 **`long+v80` 与 `D2` 强，但 `Cell 40 DNX` 在锁盒上几乎无正边际却带来 25% PubChem R1 翻转风险！** |

> **联合最终裁决**：**`DO NOT SUBMIT S17-v10 v5` → 执行 `SPLIT-ABLATE`**：
> - 先将最强、最干净、已有公开 `0.522 → 0.524` 实证且本地 `+0.07757 (P=1.000)` 的 **`long+v80 (0.65/0.35)`** 单独叠加在 `S12b (0.526)` 上验证；
> - `pc_runner DreamsFP-D2 (0.50)` 必须加锁 PubChem Rank-1 或先做 `KEEP_PC_R1=True` 单独消融；
> - **`Cell 40 DreamsNX` 暂缓上线**，直到其能在锁定 `S>6 & pop>=5` / `pc[0]` 的前提下于 `LOCKBOX + RealPop` 证明稳定正边际。

---

## 四、贯穿 21 次我方提交 + 1,071 版公开链 + Dec 1–6 前沿的五大实证规律

### 规律 1：公榜几乎 100% 确定性，噪声地板清晰可量化
- 在 `dariushafshar` [rerun_groups.csv](file:///root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/dariushafshar_casmi26-notebook-chain-changes-and-scores/rerun_groups.csv) 的 **68 组同码重跑**中，**`64/68 (94.1%)` 分数差严格为 `0.000`**；仅有的 4 组非零（`0.002–0.006`）全部发生在早期未固定 `random_state` 的 `0.369–0.423` 阶段。
- 公榜规模约 `n_pub ≈ 124–132`（不同文档口径略有差异）：**1 个 Rank-1 分子完整得失 = `0.0076–0.0081`**，**1 个 Rank 2 ↔ Rank 1 互换 = `0.0038–0.0040`**。
- **启发**：`±0.002`（例如 `S12b` 胜 `S2-v2`，或 `jnliang 0.526` 胜 `0.524`）属于 `<1` 分子级微增量（需靠本地强显著性背书）；而 `<= -0.007`（如 `S16a -0.011`、`S16b -0.018`、`S7–S11 -0.030..-0.076`）**100% 是不可辩驳的结构性缺陷**。

### 规律 2：Rank-1 极端不对称律（`KEEP1` 是高分区的生死线）
- **我方实证**：高分创新高（`S1-v2 0.523`、`S2-v2 0.524`、`S12b 0.526`）全部 `rank1_changed == 0`；而 `14/14` 次大幅下跌全部触碰了 Rank-1 或候选集/上游门控。
- **公开 1,071 版实证（高分前沿 `parent >= 0.45`，人工核验切片）**：
  - `rerank_protect_gate` 类改动（`n=35`）：**大涨 `>=+0.005` 仅 7 次，大跌 `<=-0.005` 高达 9 次**；最惨一例 `sanpier` 将 `PROTECTION_POLICY` 从 `protect_agreed_top1` 改为 `protect_main_top1` 直接暴跌 **`-0.057`（`0.461 → 0.404`）**！
  - `neural_or_ranker` 粗暴重打分类（`n=19`）：均值 **`-0.0051`**，最大单步跌幅 **`-0.124`**；`qamarmath` 在 `0.505` 底座强行混入 `DREAMS_W = 0.99` 暴跌 **`-0.023`（`0.505 → 0.482`）**；`V8: MASS → BOTH` 在多个分支稳定下跌 **`-0.021` 到 `-0.029`**。
- **Dec 1–6 前沿实证**：即使是 `jnliang 0.526` 坐拥 4 个大型自研物理神经网络（`V7/V9/V10/V11`）+ `MAGMa-v2`，在 [cell36_decoded.py](file:///root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/jnliang_0526_deep_study/cell36/cell36_decoded.py#L817-L828) 的最终 6 路融合 Step 6 中依然写死注释 **`# True-Benchmark Verified: FUSE_KEEP1 = True (lock Rank 1 unconditionally, fuse Ranks 2-25 with 6P!)`**；其仅在纯物理精准质量/加合物公式校验（`w_spec=0.0`）处允许 `fc_evidence` 微调，并在 `AN2` 仅做 Rank-2 插入（`[_lst[0], _sa_use] + _lst[1:]`，依然绝对保护 `_lst[0]`）。
- **什么时候动 Rank-1 历史上才真正成功过？** 只有两类：① **硬物理/高置信度正演门控**（`N1 challenger` 跨双底座稳定 **`+0.008 / +0.008`**，关闭即回吐 **`-0.008 / -0.008`**；`PubChem S>6 & pop>=5` / `rel>150` 在早期 `+0.007/+0.007`）；② **真正更强的上游底座模型替换**（`FPNet full`、`long` 谱编码器），而不是在多路强融合后的成品列表中用单家族外挂“硬翻顶”。

### 规律 3：真正可靠的上分源泉分布（高分前沿 `parent >= 0.45` 分类统计）

来自 [versions.csv](file:///root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/datasets/dariushafshar_casmi26-notebook-chain-changes-and-scores/versions.csv) 人工核验高分前沿（`parent >= 0.45`）：

| 干预类别 | 样本数 `n` | 均值 ΔLB | 胜率 (`>0`) | 大涨 (`>=+0.005`) | 大跌 (`<=-0.005`) | 灾难 (`<=-0.015`) | 最大单步涨/跌 | 规律裁决 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`forward_sim_n1_ice_gl`**（正演裂解/N1/ICE/GL） | `21` | **`+0.0035`** | **`47.6%`** | **`8`** | **`0`** | **`0`** | `+0.018 / -0.004` | **全场最高夏普！零大跌！** |
| **`candidate_pool_recall`**（候选库/VT/PubChemLite） | `74` | **`+0.0015`** | `43.2%` | **`12`** | `4` | **`0`** | `+0.013 / -0.008` | **零灾难！稳健扩召回（前提：不毁旧列表）** |
| **`prior_pop_mass`**（流行度/质量先验） | `44` | `+0.0013` | `36.4%` | `5` | `3` | `1` | `+0.025 / -0.016` | 早中期红利已吃干，后期再动易伤 |
| **`rerank_protect_gate`**（后置重排/门控调参） | `35` | `+0.0007` | `42.9%` | `7` | **`9`** | `1` | `+0.025 / -0.015` | **大跌多于大涨，高度脆弱** |
| **`neural_or_ranker`**（粗暴神经混入/调深度） | `19` | **`-0.0051`** | `36.8%` | `3` | `3` | `1` | `+0.023 / -0.124` | **无约束神经重排负期望** |
| **`runtime_or_disable_bug`**（超时/CPU/误关阶段） | `17` | **`-0.0062`** | `47.1%` | `3` | `5` | **`3`** | `+0.007 / -0.057` | **隐蔽杀手（含 `-0.057` / `-0.035`）** |

- **历史跨底座可复现王者**（`same_change.csv`）：`N1 challenger` 跨两个独立底座稳定 **`+0.008 / +0.008`**，关闭即同步掉 **`-0.008 / -0.008`**；`VT 虚拟天然产物层`（仅填补低置信槽位）带来 `+0.004` 至 `+0.013`；`FR 3-25`（强制锁 Ranks 1–2）与 `D-L1` 网络贡献了 `0.495 → 0.508` 的主台阶；12 月 `0.517 → 0.526` 则来自 `AS355 (KEEP1) → mizero (formula_consensus) → Omer (long 编码器) → S12b / jnliang (KEEP1 + 物理/原始峰残差)`。

### 规律 4：为何本地 CV 全面倒挂公榜（`tau_b = -0.147` 至 `-0.319`）——数学根因破案！

我们在 [shadow_lb_calibration_v1.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/shadow-lb-calibration-v1/shadow_lb_calibration_v1.json) 与 [shadow_lb_calibration_v2.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/shadow-lb-calibration-v2/shadow_lb_calibration_v2.json) 中抓到了**精确的数学机制**：

1. **MaxEnt 重加权的系统性反相陷阱**：
   - 本地 `P_CB` 上 `Base0517` 原始 `raw_rr = 0.9163`（105/120 分子已在 Rank 1）。为了强行把锚点 MRR 压低到 `target_rr = 0.517`，MaxEnt 极大压低了原 Rank-1 分子权重（导致 `P_CB` 有效样本量 `ESS` 暴跌至仅 **`20.91`**！），同时极大放大了原 `r2_25` 错题权重。
   - **恶果**：MaxEnt 在数学上**几乎抹平了 `r1_harm`（翻坏原 Rank-1 的惩罚）**，却把激进掀翻 Rank-1 碰巧撞对的错题奖励放大了数倍！结果在 `P_CB_Unweighted` 上本来是**正相关**（`tau_b = +0.2845, rho = +0.3489`），套上 MaxEnt 立刻反相成 **`tau_b = -0.1293`（`P_HARD -0.2287`、`P_2K -0.2287`、`P_NP1500 -0.3191`）**，把 `S7v5 (0.469)` 评成了全场本地第一（`0.604` vs `S12b 0.567`）！
2. **弱代理底座导致的假 `r1_net` 幻觉**：
   - 在 `P_HARD / P_2K / P_NP1500` 上，本地底座缺少完整的 `V66AG` 强融合栈（PubChem + 流行度 + ICE + GL + N1 + D-L1 + FR 3-25 + VT），所以 `S7/S8/S10` 相对弱代理底座能刷出 `+0.12` 到 `+0.17` 的假 `r1_net`；一旦上线去打真正的 `V66AG` 强 Rank-1，这些改动立刻变成 `-0.040` 至 `-0.060` 的真实 Rank-1 屠杀。
3. **跨全部面板唯一稳定、不可造假的两个真信号**（含 Codex 对 `n=9` 的统计审慎校正）：
   - **真信号 A：`r1_harm` 与 `r1_flip_rate`（全场最稳负相关）**：在 `P_CB`（`tau_b = -0.4717, p=0.0213, rho = -0.6131`）、`P_HARD`（`rho = -0.6669`）、`P_2K`（`rho = -0.6669`）、`P_NP1500`（`rho = -0.6611`）上全部高度稳定；在 `v2 P_HARD` 中，`S12b` 的 `r1_flip_rate = 0.000`，而崩盘组无一幸免（`S7/S8 = 0.121`、`S10 = 0.124`、`S4 = 0.252`、`S9 = 0.489`）。
   - **真信号 B：无加权多面板 `r2_10_lift`（Ranks 2–10 净排序力）**：在 `P_HARD_MaxEnt` 上曾呈现 `tau_b = +0.9718, rho = +0.9916`，但 Codex 严正提醒——该指标仅 `n=9` 且含平局，在 `P_CB_Unweighted` 上反而因 R1 破坏者把真答案甩进 R2–10 而呈负相关（`-0.388`），因此**绝不可把 `r2_10_lift` 单独神化**，必须与 `r1_harm == 0` 强绑定使用！

### 规律 5：全新的「防自欺五门禁验证协议」（若早启用，可 100% 拦下历史全部 14 次暴跌）

未来任何改动想申请提交，**必须同时通过全部 5 道硬门禁（一票否决）**：

1. **门禁 1 — Rank-1 硬不变性审计**：除非是经独立锁盒验证的**纯上游编码器/正演模型升级**，所有后置重排与外挂通道必须满足 `rank1_changed == 0`、`r1_harm == 0`；若涉及上游 `pc_lists` 改写，必须锁住 `pc[0]`（或完整保护 `S>6 & pop>=5` 与 `rel>150` 两类晋升）并审计实际 `R1_flip_rate`。
2. **门禁 2 — 双世界强制评测（`RealPop` 否决权）**：必须同时在 **`RealPop`（含真实生产流行度先验）** 与 **`PureMS2` / `TruthPop0`** 上评测；**`RealPop` 必须点估计 `>= 0` 且 95% CI 下界受控（不出现 `-0.014` 级深尾）**，严禁用 `TruthPop0` 覆盖 `RealPop` 的红灯！
3. **门禁 3 — 多面板无加权 Ranks 2–10 正增益**：在至少 2 个独立未加权面板（`P_HARD`、`P_2K`，并以 `P_NP1500` 作防退化护栏）上满足 `r2_10_lift > 0` 且 `>= 4/5` 折为正；**永久废除 MaxEnt 综合分作为选模目标**。
4. **门禁 4 — 单因素归因 & 强制零权重同构测试**：单次提交只测 **1 个** 主变量（禁止 `S16c2` / `S17` 式三合一盲盒），且必须先过 `w = 0` 比特级 SHA-256 恒等测试。
5. **门禁 5 — 隐藏集时耗硬预算**：新增模块按 `400` 分子外推总墙钟时间必须 `<= 10 分钟`，严禁逼近 `ANALOG_MAX_HOURS = 6.5h` 与 `TIME_GUARD_HOURS = 7.5h` 红线。

> **历史回测检验**：用这 5 道门禁回看我方 21 次提交——`rank5` 系列（撞门禁 1）、`S3/S4`（撞门禁 1+2）、`S7–S11`（撞门禁 1+3）、`S15c`（撞门禁 1）、`S16a`（撞门禁 1+2，`vt0_fair_350` 仅 `32.1%` 胜率）、`S16b`（撞门禁 1+2+5）**14/14 全部被提前拦截**；而 `S1-v2`、`S2-v2`、`S12b` 全部绿灯通过！

---

## 五、终局 8 天（Dec 6 → Dec 14）铁律驱动执行清单

### 永久封杀清单（即刻停止投入一秒算力或一次提交）
- ❌ **全线封杀 FIORA 路线**（`S15c -0.005` / `S16a -0.011` / `S16b -0.018` 三连败，本地 `Fair_VT0` 胜率 `32.1%`、`RealPop` 无正收益、CPU 构图慢且 `HCD` 硬编码）
- ❌ **禁止无保护改写 `pc[0]` / 撕裂 `pc_fz` 与 `promotion_evidence['S']`**（`S16b` 与当前 `S17-v10 v5` 的共同死穴）
- ❌ **禁止多变量捆绑盲投**（`S16c2`、`S17-v10 v5` 三合一）
- ❌ **永久弃用 MaxEnt 重加权总分选模**，永久弃用 `TruthPop0` 单边背书上线
- ❌ **历史已证伪项保持永久封杀**：`Bio-prior` 主加权、`DreaMS-v5`、`two-isomer tanh`、无 PPM 过滤召回、`1/(rank+1)` 丢弃连续分、`adduct_smarts` 反号特征

### 最高期望收益排序（Dec 6 → Dec 14，严格按规律 2 & 3 排序）

1. **P0（最先验证，最高夏普）：拆分 `S17`，先单测 `S12b (0.526) + long+v80 (0.65/0.35)`**
   - 理由：纯上游谱编码器升级（`Val1000` `+0.07757 MRR, 237W/59L, P=1.000`），已有公开 `0.522 → 0.524` 迁移先例，不碰 Cell 40 `pc_lists.json`、不破 `KEEP1`、几乎零时耗增加。
2. **P1（第二单因素消融）：`pc_runner DreamsFP-D2 (0.50)` + 硬锁 `KEEP_PC_R1`（不含 `Cell 40 DNX`）**
   - 理由：`DreamsFP-D2` 在 `LOCKBOX_sealed20` 上 `fp_only +0.07251 (P=1.000)` 且 `v10_prior` 零伤害（`0.00000`），耗时仅 `11.89s / 12 mol`（隐藏全集 `~6 min`），比 `Cell 40 DNX` 干净得多。
3. **P2（向 0.535–0.545+ 突破的真正新信号家族 — 紧扣规律 3 的 `forward_sim` + 上游表征）**：
   - **路线 A（跨模型正交叠加）**：在 `S12b + long+v80`（或与 `jnliang 0.526` `FUSE_KEEP1=True` 6P 框架融合）上验证 `MAGMa-v2`（`1.8 ms/mol` 纯物理断键）+ `V10/V11` 正演/异构体交叉注意力的正交增益（严格遵守 `FUSE_KEEP1=True`、核清 `train.parquet` 衍生物合规则后仅作为 Ranks 2–25 融合特征或训练参考）；
   - **路线 B（自研硬核上游表征，RTX 4080 32GB 本地可训）**：按三轮辩论锁定方案训练 **29-adduct（覆盖率从 `81.5%` 提至 `99.96%`！）+ 多指纹 `H1-MultiFP` / 同式硬异构体交叉注意力模型**，把真正解决 `18.49%` 训练集与 `31` 条测试集 `[M+CH2O2-H]-` 归零缺陷的新信号注入上游（并先在本地五门禁上过关）。
4. **P3（终榜双轨锁定，`Dec 13–14` 封版）**：保留 **1 发最强全证据综合版（含流行度，冲击 `0.535–0.545+`）+ 1 发零流行度纯 MS2 堡垒版（`S1-v2 / S14c` 系升级）**，防范私榜分子流行度分布漂移。
