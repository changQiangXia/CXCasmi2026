# CASMI 2026 `S32-L0-R2ONLY` 研发、对抗评审、本地全规模压测与 Kaggle T4 实机验收归档报告（2026-12-08）

> **候选标识**：`S32-L0-R2ONLY`（Kaggle Kernel: `intoxicatinglips/casmi26-s32-l0-r2only` v1，私有数据集: `intoxicatinglips/casmi26-s32-meta`）
> **严格合规**：100% `[CLEAN-INTERNAL]`（仅使用官方 `train.parquet` / `Frozen[36]` 缓存 + `train_structs.parquet` + 既有合法权重；`n_s31_models == 0`；未动任何冻结尺子）
> **提交纪律**：已完成全部本地压测与 Kaggle T4 实机 smoke commit（9/9 回执 100% GREEN），**尚未提交 scoring**（保留 `4/5` 当日提交额度）。

---

## 1. Phase 0–1 黑科技证伪与筛选结论

1. **BT-1（官方 `IK14` 互变异构去重）— 证伪淘汰**：`cb 0/120`、`hard 0/500`、`np1500 3/1500 (dMRR=0.00000)`、`np246 0/246`、`live_smoke12 0/12`。
2. **BT-2（11 维符号断键与中性丢失 MLP）— 证伪淘汰**：与 `S20/S22` 裂解图高度冗余，压低 `CV5.0 (-0.00075)`、`W1 dP1` 与 `np246`。
3. **BT-3（多视角可靠性加权 `4xXPhys`）— 证伪淘汰**：虽在 `dual/neg_only` 略涨，但损伤 `pos_only (-0.0045 CV5.0 / -0.0083 np246)`，整体持平。
4. **树模型残差 `M1` / `M0+M1` — 证伪淘汰**：在 World 1 上过拟合阈值，零样本 `np246` 上比凸模型 `M0` 低 `-0.029 ~ -0.047`。
5. **BT-4 v2（零泄露生物合成分子网络 MolNet）— 突破过关**：
   - 源码：[src/s32_blacktech_molnet.py](file:///root/autodl-tmp/enveda-casmi-2026/src/s32_blacktech_molnet.py)（SHA `83283241f704...`）。
   - 仅消费 `Frozen[36]` 产出的 `work/spec_{meta.parquet,off.npy,mz.npy,it.npy}` + `train_structs.parquet`（精确 SHA `f20aa1ca...`），剔除 168,717 条无效/NaN/二聚体行，保留 `pos=258,202 / neg=112,155`（0 NaN）。
   - 双重类比窗（`0.05 <= |d_prec| <= 250` 且 `0.05 <= |d_nm| <= 250`），`is_biosynthetic_dm` 严格按有限中性质量差判定；5 路反泄露审计（`ExclIK14 / InfParity / NoSameScaf / TimsTOF / ShuffledNull`）全过，与 8 个神经网络专家的 Spearman 相关性仅 `+0.26 ~ +0.35`。

---

## 2. `cdx(max)` 对抗审阅锁定架构：`S32-L0-R2ONLY`

- 审阅底稿：[cdx_s32_spec_reply.md](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s32_research/cdx_s32_spec_reply.md)（456,634 tokens 深度审计）。
- 签名模型：[s32_l0_r2only_model.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s32_research/s32_l0_r2only_model.json)（`model_sha256 = 16faff5fdf0257a6d89a66bfdc66d2f13326af2e43597647a9331799e7ec84af`），代码：[s32_listwise_mrr.py](file:///root/autodl-tmp/enveda-casmi-2026/src/s32_listwise_mrr.py)。
- **核心设计**：
  - 10 特征全非负凸列表 MRR 模型（`base_scale=1.2`, `lam=60.0`, `mrr_weight_power=0.35`，`dd_mean_z` 掩码标准化排除 `tof2k` 零值，零中位数/零填补）：
    `p4_mean_z=0.1866, p4_min_z=0.2529, p4_agree_lead=0.3536, xp_raw_mean=0.5897, dd_mean_z=1.3825, cons_4p_xp_min=0.0545, mn_mod_w_z=0.2941, mn_mod_max_z=0.1828, mn_nl_w_z=0.0626, mn_bio_w_z=0.1378`。
  - **严格 `L0-R2ONLY`**：Rank-1 绝对锁死（`new[0] == old[0]`，`0` 次 Rank-1 翻转），候选集合绝对不变（`Counter(new) == Counter(old)`），`S32_LISTWISE_ALPHA=0` 实测真正零写入回退 `S31a`。
  - **生产对齐升级**：`Outer[37]` 与 `Outer[42]` 为全部有效分子产出完整 `D2/DNX` 与 `4xXPhys` 特征，但 `S31a` 既有应用护栏 100% 保持不变；`Outer[43]` 内存即时构建 BT-4 v2 索引（`sparse_chunk=128`）并原子写入。

---

## 3. 三世界零泄露实测成绩（详见 [s32_cdx_prelock_audit.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s32_research/s32_cdx_prelock_audit.json)）

| 评估世界 / 面板 | `S31a` 基线 | **`S32-L0-R2ONLY`** | 相对 `S31a` 净增益 | Rank-1 翻转 | 对照 / 显著性 |
|---|---:|---:|---:|---:|---|
| **W1 下游 `P1` (OOF + ZS `cb`)** | `+0.00885` | **`+0.01638`** | **`+0.00753`** | `0` | 严格击败 W1 Shuf (`+0.00519`) |
| **W1 下游 `P2` (偏难私有)** | `+0.01254` | **`+0.02002`** | **`+0.00748`** | `0` | 严格击败 W1 Shuf (`+0.00550`) |
| **W1 `cb` (120 题零样本)** | `+0.00417` | **`+0.01164`** | **`+0.00747`** | `0` | `VETO PASS`（对 `0531` 与 `S31a` 双过） |
| **W1 `hard` / `np1500` / `tof2k`** | — | — | **`+0.00642` / `+0.01015` / `+0.00564`** | `0 / 0 / 0` | 全线正增益 |
| **W2 零样本 `np246_d2_05dnx`** | `0.49866` | **`0.52964`** | **`+0.03098`** | `0` | 95% CI `[+0.02205,+0.04004]`, `p=1.0000`, `shuf=+0.01884` (`BT4=+0.01214`), 三极性 & `MW>=450` 全正 |
| **W2 零样本 `np246_base_fp25` / `d2`** | `0.47941` / `0.49462` | **`0.50838` / `0.52090`** | **`+0.02897` / `+0.02628`** | `0 / 0` | `p=1.0000` |
| **W3 零泄露 `CV5.0` (`n=1,097`)** | `0.68392` | **`0.68791`** | **`+0.00399`** | — | 95% CI `[+0.00098,+0.00726]`, `5/5` 折全正，三极性全正，`Shuffled=+0.00000` |

> **相对 `S28b (0.531)` 净优势**：World 1 全链路（含 PubChem B2 检索）`P1 +0.01431` / `P2 +0.01699`；World 2 零样本 `np246` `~0.4450 → 0.52964 (+0.08464)`；World 3 `CV5.0` `+0.0394`。

---

## 4. 本地 5 项压测与 Kaggle T4 实机 Smoke 验收（100% GREEN）

### 4.1 本地 RTX 4080 压测（[s32_e2e_report.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s32_stress_test/s32_e2e_report.json)）
- **Test 1（结构与冻结完整性）**：`989,868 B (< 1 MB)`，45 个外层 cell（42 个与 `S31a` 逐字节一致），28 个数据集，`n_s31_models == 0`。
- **Test 2（实机 GPU Smoke12）**：`commit_dryrun_ok`，`12/12` active，`0` NaN，`0` Rank-1 翻转，`submission.csv` inode/mtime/SHA 完全不动。
- **Test 3（护栏与 rerun 原子写入）**：`alpha=0` 实测零写入（inode/mtime/SHA 不变）；`7.5h` 超时与缺失目录故障注入优雅回退 `preserved_s31a`；模拟 rerun `applied` 原子替换通过。
- **Test 4（基准 Bit-Parity）**：用已打包 `casmi26-s32-meta` 精确复现 `cb +0.007474`、`np246 +0.030979`（`diff < 4e-6`，0 R1 翻转）。
- **Test 5（Gate J9 — 真实 `400×25 = 10,000` 对全规模实测）**：索引 `81.97s (<240s)` + 特征 `30.48s (<420s)` + 评分 `0.44s` = 总计 **`113.08s (<900s)`**，增量内存 **`455.2 MB (<8192 MB)`**，`400/400` 全部有效、0 NaN、0 Rank-1 翻转。

### 4.2 Kaggle T4 实机 Smoke Commit 回执（[kaggle_smoke_receipts/](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s32_stress_test/kaggle_smoke_receipts/)，9/9 GREEN）
- **Kernel**: `intoxicatinglips/casmi26-s32-l0-r2only` v1 (`COMPLETE`, ~49 min total; `session_start_h = 0.7878h`).
- **`000-s31a-b2subproc-pc-audit.json`**: `status="ok_2subproc"`, `torch_in_fork_proc=false`, `pre_fork_rss_mb=36.6 MB`, `12/12` PC!
- **`000-wave10-pubchem-receipt.json`**: `status="applied"`, `12/12` non-empty, `n_rescued_from_ext=43`, `0` errors!
- **`000-e160-s31a-d2dnx-receipt.json`**: `status="applied"`, `12/12` D2 & DNX, `0` NaN, `0` ICE/GL touch, `0` PinR1 violations!
- **`000-s31a-4xphys-d6-ovf-receipt.json`**: `status="commit_dryrun_ok"`, `n_s31_models=0`, `4/4` XPhys models `12/12`, `0` NaN, `elapsed_s=25.61s`!
- **`000-s32-l0-r2only-receipt.json`**:
  - `status="commit_dryrun_ok"`, `alpha_zero_parity_ok=true`, `n_s31_models=0`
  - `bt4_index_s=97.9s`, `bt4_feature_s=1.57s`, `elapsed_s=114.72s (<300s)`
  - `bt4_ref_counts={pos: 258202, neg: 112155, rejected_invalid_rows: 168717}`, `n_with_nbrs=12/12`, `n_rejected_adduct_specs=0`
  - `coverage`: `4P 12/12`, `4xXPhys 12/12`, `D2 12/12`, `DNX 12/12`, `BT4 12/12`, `ICE/GL 11/12`
  - `dryrun_stats`: `scored_active=12/12`, `n_nan_scores=0`, `tail_changed=12/12`, `passthrough=388`
  - `dryrun_validation`: `n_rows=400`, `rank1_changed=0`, `multiset_changed=0`
  - `s32_delta_rss_mb=565.1 MB`, `proc_vmhwm_mb=4921.5 MB`, `mem_avail_mb=27439.4 MB`, `free_disk_mb=17587.9 MB`
- **`000-v66ag-proof.json`**: `rows=400`, exact SHA `02d821754b4abfb69f2820c898d1e36b9f87fea8c13a4c6310beb74295ad050e` (bit-identical to `S30a`/`S31a` commit smoke!).

---

## 5. 结论与 `S33` 衔接
- `S32-L0-R2ONLY` 已是经过本地全规模与 Kaggle T4 双重实机 GREEN 认证的**随时可提交强候选**（同时保留为 `S33` 的 0–43 格逐字节冻结母体）。
- 接下来将严格遵循 `cdx(max)` 联合签发的设计规范（[cdx_s33_council_reply.md](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s33_research/cdx_s33_council_reply.md)），在 `S32` 之上依次证伪与孵化 `S33` 五张大牌（Card 1 `L1` 安全尾捞 → Card 2 低自由度自适应 Rank-1 → Card 3 真跨范式 `S33-CrossIso-v1` → Card 5 跨分子式快验 → Card 4 四重锁生合成图编辑盲测）。
