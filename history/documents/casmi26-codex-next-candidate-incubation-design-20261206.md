## 结论先行

这轮应孵化 **`S18a` 先行 + `CV-v3` 立即落地 + `S19` 选择 Arch II `H1P-29Adduct-Phys`**。

但要修正一个措辞：`S18a` 在代码层是 **100% 可分离**，不是“100% 零风险”，而且目前也**没有证据证明它已通过五道门**。现有 `long+v80` 证据主要是 Val1000/同式候选池；没有跑过 `RealPop/P_HARD/P_2K` 的完整生产路径。因此裁决是：

> **GO：允许作为首个孵化候选进入 CV-v3 和 T4 Commit Smoke。**  
> **NO-GO：在五门向量出来前，禁止称其“全门通过”或做任何提交。**

全程遵守 Submission Freeze；本轮没有改文件、训练、推送或提交。

---

# Decision 1：`S18a` 是否真的能做干净拆分

## 1. 已核实的代码事实

[S12b metadata](/root/autodl-tmp/enveda-casmi-2026/notebooks/submission/candidate-s12b-v7-s2base-flare-safe/kernel-metadata.json) 当前是 **20 个 datasets + 1 个 kernel source**。[S17 metadata](/root/autodl-tmp/enveda-casmi-2026/notebooks/submission/candidate-s17-v10-s12b-long-d2-dnx/kernel-metadata.json) 是 **23 个 datasets**，即新增：

- `ahmedberatozer/casmi26-spectrum-model-long`
- `ahmedberatozer/casmi26-dreamsfp-d2`
- `intoxicatinglips/casmi26-wave10-dreamsnx`

所以 `S18a = S12b + long` 是 **21/50 datasets**，还有 29 个槽位，容量完全安全。

[stage_wave10_champion.py](/root/autodl-tmp/enveda-casmi-2026/scripts/stage_wave10_champion.py) 实际把 `S17` 拆成两条完全独立的补丁：

1. `patch_outer_cell_10()`：只实现 `0.65*z(long) + 0.35*z(v80)`。
2. `patch_frozen_cell_7()`：修改 Frozen Cell 34 的 `pc_runner D2` 和 Cell 40 的 `DreamsNX`。

`S18a` 必须**只复用第 1 个函数，绝不调用第 2 个函数**。

### `long+v80` 实际修改范围

只修改 Outer Cell 10：

- 从 `/kaggle/input/**/spectrum-model-long/final_model.pt` 查找模型；
- 校验 SHA-256 `38019478009a6b6f78a31a1d32e776efdb6ec88b436a295ac15afd8ef11ffe80`；
- 生成 `/kaggle/working/long_bundle`；
- 写 `000-wave10-spec-long-receipt.json`；
- 对 primary 和 outsider 两份神经特征同时修改：
  - `neural_score`
  - `neural_cos`
  - `neural_fp`
  - `neural_std`
  - `neural_ok`
- 原子覆盖：
  - `/kaggle/working/neural_candidate_features.parquet`
  - `/kaggle/working/outsider_neural_features.parquet`

它**不直接修改**：

- `pc_lists.json`
- Frozen Cell 34 `pc_runner.py`
- `V17_PATCH`
- Frozen Cell 40 `pc_lists`
- `promotion_evidence`
- `pc_fz`
- `DreamsNX`

但注意：Outer Cell 36 会读取这两个 neural parquet，后面的 Cell 37 再做 Wave-7 Safe Residual。因此它是“上游神经证据变更”，不能简单称为纯 post-hoc。最终 Rank-1 和候选集仍必须通过真实运行回执验证。

[S17 的 46.3 分钟 T4 Smoke](/root/autodl-tmp/enveda-casmi-2026/remote_outputs/s17_v10_v5_smoke/000-wave7-receipt.json) 已证明完整路径可跑，且 `rank1_changed=0`、`exact_candidate_set_preserved=true`，但只有 12 个可见分子，不能外推到隐藏集。`S18a` 去掉 D2/DNX 后预计仍主要由 V66AG、ICE/GL 占据时间，现实 T4 Smoke 是 **43–50 分钟**，不是 10 分钟。

## 2. 五门当前状态

| Gate | 当前证据 | 裁决 |
|---|---|---|
| G1 Rank-1 | S12b 最终 Cell 37 自带 `rank1_changed==0` assertion；S17 Smoke 也为 0 | **条件通过，必须重测 S18a** |
| G2 RealPop/PureMS2 | 只有 Val1000 `δ=+0.07757, 237W/59L, P=1.000`；没有 RealPop/PureMS2 | **未验证** |
| G3 P_HARD/P_2K R2–10 多折 | 没有 `long+v80` 的四面板重放 | **未验证** |
| G4 单因素 + no-op | 单因素代码上成立；否证测试尚需实现 | **可快速实现** |
| G5 Runtime | S17 全路径只有 46.3 分钟，`long` 替换 `v1` 不额外增加一次模型前向 | **通过，但需 S18a Smoke 复核** |

所以不能写“S18a 已通过五门”。正确状态是：

> **Surgical split GO；五门中 G4/G5 基本通过，G1 条件通过，G2/G3 必须由 CV-v3 补证。**

## 3. `w=0` 必须是“关闭补丁”，不能只是权重置零

`S18a` 应暴露两个独立参数：

```python
S18A_LONG_ARM = True
S18A_W_LONG = 0.65
```

No-op 时要令 `S18A_LONG_ARM=False`，直接走 S12b 原始的 `0.50*v1 + 0.50*v80` 分支。  
仅设置 `W_LONG=0` 会得到 `1.0*v80`，不是 S12b，哈希测试会错误地失败。

验收要求：

- `S18A_LONG_ARM=False` 时 notebook 输出、neural parquets 和相关 submission SHA-256 与 S12b 完全一致；
- `S18A_LONG_ARM=True, W_LONG=0.65` 时 long receipt 为 `status=applied`；
- 不允许 fallback 到 `v1` 后仍然报 green；
- 除 Outer Cell 10、metadata、文件名和 receipt 外，其余 38 个 outer cells 比特级不变；
- 禁止出现 `dreamsfp-d2`、`dreamsnx`、`wave10_pubchem_d2_dnx` 或 Frozen Cell 34/40 修改。

## 4. `S18b` 应暂缓，先做 D2-only RealPop 审计

[S17 PubChem receipt](/root/autodl-tmp/enveda-casmi-2026/remote_outputs/s17_v10_v5_smoke/000-wave10-pubchem-receipt.json) 的 `n_changed_r1=3` 是 **D2+DNX 捆绑后的结果**，不是 D2-only；20 分子 lockbox 中 D2-only 有 `+0.07251 MRR`，但报告没有可靠给出 `pc[0]` 翻转审计。

因此 `S18b` 的第一项不是 staging，而是：

- 在 `P_CB=120` 上 replay D2-only blending；
- 输出 `raw_pc_r1_flip_rate`、`n_changed_r1`、`n_r1_protected_rel150`；
- 检查 `pc` Top-25 集合哈希是否变化；
- 检查 `pc_fz` 与 `promotion_evidence["S"]` 是否一致；
- 检查新增 `ext_pc` 是否进入 Rank 1–5；
- 检查 120 分子全路径推理墙钟。

Go 条件：`pc[0]` 身份零变化；若无法做到零变化，则必须显式硬锁 `pc[0]`，且最终 `rank1_changed=0`、候选集哈希不变、`n_errors=0`。  
**顺序必须是 `S18a` 先完成，再决定是否启动 `S18b`。**

---

# Decision 2：`CV-v3` 的具体最小实现

## 1. 四个固定面板

| 面板 | 文件 | 规模 | 用途 |
|---|---|---:|---|
| `P_CB / RealPop` | `experiments/clean-eval-v2/cohort_b_v4.parquet` | 120 mol / 3,000 rows | 真实流行度底座，一票否决 |
| `P_HARD` | `experiments/hardiso-timstof500-v2/hardiso_timstof500.parquet` | 500 mol / 12,500 rows | 同式近异构体，R2–10 主证据 |
| `P_2K` | `experiments/clean-eval-v3/cohort_timstof2000.parquet` | 2,000 mol / 48,289 rows | timsTOF 大面板，R2–10 第二证据 |
| `P_NP1500` | `experiments/clean-eval-v2/cohort_np1500_v4.parquet` | 1,500 mol / 29,735 rows | 防退化守卫 |
| `HardIso-HighPeak` | 从 P_HARD 在线派生 | **269 mol** | 高密峰锁盒 |

HardIso-HighPeak 的精确派生逻辑：

```python
max_decoy_tan = max(tanimoto_to_true where label == 0)
keep = (max_peaks >= 150) & max_decoy_tan.between(0.60, 0.85, inclusive="both")
```

已离线核对为 **269 个分子**，五折数量为 `52/46/54/59/58`，足以做 `4/5` 折检查。

## 2. 必须加载的现有缓存

[CV-v3 应复用这些文件](/root/autodl-tmp/enveda-casmi-2026/experiments)：

```text
experiments/clean-eval-v2/cohort_b_v4.parquet
experiments/clean-eval-v1/cohort_b_enriched.parquet
experiments/hardiso-timstof500-v2/hardiso_timstof500.parquet
experiments/hardiso-timstof500-v2/hardiso_timstof500_spec_idx.parquet
experiments/hardiso-timstof500-v2/marason_arm_u_oof.parquet
experiments/clean-eval-v3/cohort_timstof2000.parquet
experiments/clean-eval-v3/cohort_timstof2000_spec_idx.parquet
experiments/clean-eval-v3/cohort_timstof2000_frnet_phys.parquet
experiments/clean-eval-v2/cohort_np1500_v4.parquet
experiments/rawpeak-flare/cohort_b_preds.parquet
experiments/rawpeak-flare-v2-large/cohort_b_preds.parquet
experiments/dreams-v5-fast-gine/cohort_b_preds.parquet
experiments/rawpeak-flare/oof_fold{0..4}.npz
experiments/rawpeak-flare-v2-large/oof_fold{0..4}.npz
experiments/dreams-v5-fast-gine/oof_fold{0..4}.npz
oof/s1_v2_cohort_b_oof.parquet
oof/s2_v2_cohort_b_oof.parquet
oof/s3_v3_super0521_dreams_oof.parquet
oof/s4_v3_pure_ms2_fortress_oof.parquet
```

谱图回放底层统一使用：

```text
data/wave5_165m/meta.parquet
data/wave5_165m/peaks_mz.npy
data/wave5_165m/peaks_int.npy
data/wave5_165m/peaks_len.npy
data/wave5_165m/dreams_embs_fp16.npy
data/unified_pool_structures_v1.parquet
```

历史校准额外只读：

```text
experiments/shadow-lb-calibration-v2/shadow_lb_calibration_v2.json
experiments/scored_postmortem_20261206/our_kaggle_submissions_live.csv
```

## 3. `scripts/eval_cv_v3.py` 的完整结构

接口：

```bash
python scripts/eval_cv_v3.py \
  --candidate s18a \
  --scores experiments/cv-v3/scores/s18a \
  --parent s12b \
  --panels cb,hard,tof2k,np1500,hard_highpeak \
  --out experiments/cv-v3/runs/s18a
```

`scores/s18a/` 中每个 panel 一个 parquet，至少包含：

```text
molecule_id, smiles, metric_key, fold, label, formula,
baseline_rank, parent_score, candidate_score
```

模型生成 score artifact 不计入 `<2 min`；**数表重放、bootstrap、四门向量生成必须 `<2 min`**。

算法顺序：

1. 验证每个 molecule 恰好一个 `label=1`，fold 在 0–4，metric key 组内唯一。
2. `P_CB` 用 `base_score`/S12b replay 作为 parent。
3. `P_HARD/P_2K/P_NP1500` 复用 Shadow-LB 的 zero-pop incumbent：
   `0.45*z(FRNet) + 0.35*z(DreaMS-v3/v4) + 0.20*z(exp(-0.5*(ppm/5)^2))`。
4. 对 parent 和 candidate 都执行相同生产 policy：
   - S12b：`reorder_molecule_safe_residual(mode="s12_s2base_flare")`
   - S18a/S19：先替换上游 neural score，再走同一 policy
   - 强制 `KEEP1=True`，若测 Rank 2–25 外挂则仅允许 Ranks 2–25。
5. 真 scaffold 从 `label==1` 的 SMILES 计算 Bemis–Murcko scaffold；空 scaffold 回退到 canonical SMILES，禁止把所有无环分子并成一组。
6. 每个 fold 内按 scaffold cluster 重采样，再按 fold 权重合并，10,000 次 paired bootstrap，固定 seed `20261206`。
7. 输出 JSON，不输出单一综合分。

## 4. 五个指标的精确定义

```text
R1FlipRaw = mean(mol)[candidate_raw_top1_identity != parent_top1_identity]

R1ChangedFinal = mean(mol)[candidate_final_top1_identity != parent_final_top1_identity]

R1Harm = mean(mol)[
    parent_truth_rank == 1 and candidate_truth_rank > 1
]

RR2_10(rank) = 1/rank if 2 <= rank <= 10 else 0
R2_10_Lift = mean(mol)[RR2_10(candidate) - RR2_10(parent)]

RealPopMRR = unweighted mean RR25 on P_CB
PureMS2MRR = unweighted mean RR25 on P_NP1500 + no-pop P_HARD/P_2K anchors
```

`R1FlipRaw` 和 `R1ChangedFinal` 必须分开报告：上游允许 raw 翻转，但最终必须硬锁；post-hoc 候选两者都应为零。

## 5. CV-v3 冻结门禁

| Gate | Incubation PASS | Strong Promote |
|---|---|---|
| G1 | `R1ChangedFinal=0` 且 `R1Harm=0` | raw/upstream 也显式保护 |
| G2 RealPop | 点估计 `>=0`；CI 下界 `>=-0.002` | `Δ>=+0.002` 且 CI 下界 `>0` |
| G2 PureMS2 | 点估计 `>=0`；CI 下界 `>=-0.002` | 4/5 folds 为正 |
| G3 R2–10 | P_HARD、P_2K 均 `>0` 且各 `>=4/5` folds 正 | 两面板同时满足 |
| G3 Guard | P_NP1500 `>=-0.003` | `>0` |
| HardIso-HighPeak | ΔMRR `>=0`，无 R1 harm | ΔMRR `>0` 且 4/5 folds 正 |
| G4 | `w=0` SHA-256 与 parent 完全一致 | 同左 |
| G5 | 新增 400 分子推理 `<10 min` | 目标 `<5 min` |

任何 MaxEnt、总体加权综合分、`TruthPop0` 单边修正，直接视为 FAIL。历史 `S1..S16b` 只用于 self-check：脚本应能复现“大跌幅先触发 R1 harm/flip”与未加权多面板结论，不能把历史 LB 权重当作评分权重。

---

# Decision 3：`S19` 架构选择

## 1. 四路比较

| 架构 | 真实增量来源 | 4080 成本 | T4 新增推理 | 风险 | 裁决 |
|---|---|---:|---:|---|---|
| Arch I `V11++ / IsomerDiff-PhysNet` | 候选集内相对异构体判别 | 8–12h | 约 2–5m | 极高，物理图、pairwise bias、listwise 联动、折泄漏和打包同时引入 | **条件后备，不是今晚主攻** |
| Arch II `SpecEnc-29Adduct-Phys` | 修正 18.49% 加合物归零，补物理峰信号 | 5–7h + 1h cache | 目标 2–5m，硬上限 10m | 中等，可 drop-in 到 long/v80 接缝 | **主攻** |
| Arch III 生成式 simulator | 正演裂解与 missing-peak residual | 10–16h | 很容易 `>10m` | 最高；训练、残差、融合三处同时不稳 | **Kill** |
| Arch IV jnliang 权重移植 | 已有公开 pretrained V10/V11 | 0h train | 单 V11 约 3–6m；完整 6P 明显超 10m | 权重可下载但无 trainer，最终合规链不完整；已高度公开同质 | **只作离线 oracle，不做 final** |

Arch IV 的事实：V11 dataset 中确有 `best_validation_v11_isomercross.pt`、`final_v11_isomercross.pt` 和 kit；23+4 的数据槽也放得下。但数据没有 trainer、训练数据 manifest、fold optimizer 细节。它不是最后的 prize-final 组件。完整 jnliang 6P 也不满足新增推理 `<10 min`。

## 2. Stage 3A：先做纯物理快筛

### A1 `MAGMa-v2+`

从 [magma_v2_kit.py](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/jnliang_0526_deep_study/kits/magma_v2_kit.py) 移植，只改四点：

1. 将 `n_atoms > 96` 直接返回空结果，放宽到 `128`；只有 128 项零错才试 160。
2. 增加候选列表内峰值 TF-IDF：
   `IDF(peak)=log(1+K/count_explained(peak))`，约 30 行。
3. 加入 `[M+CH2O2-H]-` 的 HCOOH 中性丢失；
4. 只在同一 molecule 的 Ranks 2–25 内融合，`FUSE_KEEP1=True`。

这一步是 CPU 为主，400 分子新增推理应在 **1 分钟内**，4090/4080 上不需要训练。  
Go：RealPop 不降、P_HARD/P_2K R2–10 各 `>=4/5` 折正、HighPeak 不降。否则永久丢弃该增强，不退化成“全列表重排”。

### A2 零训练物理探针

拆成三个独立臂，避免一次捆绑：

- **同位素**：由候选式估算 `M+1 (13C)`、`M+2 (34S/37Cl/13C2)` 期望，与母离子以上 `+1.00335/+2.00671 Da` 实测强度比较；
- **BPI/极性质量门控**：`log10(BPI_pos/BPI_neg)` 只作为分子级 quality gate，不能单独决定候选顺序；
- **多加合物质量一致性**：29-adduct neutral mass 的 median/IQR/最大 ppm；只用 `<5 ppm` 支持，不把缺失 adduct 当负证据。

每臂先单独计算 `ΔMRR`，禁止先调 λ。只在 P_HARD/P_2K 训练折上选一个小固定残差，RealPop 与 HighPeak 用作外部否决。任一臂 RealPop 点估计下降或 R1 harm 非零，直接删除该臂。

## 3. Stage 3B：推荐 Primary `S19-H1P`

主模型是 **Arch II 增强版**，不是重写 V11：

- `float64` 预计算 `mz`、neutral loss、mass defect，再用 sin/cos 相位；`k=1..256` 对应约 `3.9 mDa`；
- 多基 Kendrick 特征：`O/H2O/H2/C2H2O/C6H10O5` + nitrogen parity；
- 29-adduct vocabulary 与所有 formate/acetate/水丢失 alias；
- 29 个 ID 覆盖 `99.962%` 训练谱和 `100%` 可见 test 谱；
- stepped-CE 展开为 `ce_min/mean/max/span/is_stepped`；
- `log10(BPI)`、`n_peaks_raw`、`M+1/M+2`、多加合物 ppm；
- multi-lib/instrument GRL；
- 4,263-bit binary Multi-FP：Morgan-2 2048 + Morgan-3 1024 + Path 1024 + MACCS 167。

### 训练超参

```text
peak tokens: max 96
width: 256
peak Transformer: 4 layers, 8 heads, FFN 1024, Pre-LN
molecule tower: 4263 -> 512 -> 256
embedding: 256
batch: 256 molecules
hard negatives: 32/query，negative pool 256
optimizer: AdamW, lr 2.5e-4, wd 0.01, clip 1.0
schedule: 80,000 steps, 4k warmup, cosine to 2e-5
loss: listwise CE @0.07 + 0.5*MultiFP BCE
       + 0.10*isotope/adduct auxiliary + ramp GRL 0->0.1
autocast: FP16
critical math: mass defect、neutral mass、softmax、normalization 用 FP32
early stop: patience 5，最小改善 0.003
seed: 42
```

4080 预计 **5.5–7 小时**完成 held-out + refit；cache 1 小时。T4 不训练，只加载 25–40MB checkpoint；新增推理硬预算 **10 分钟**，目标 **<=5 分钟**。

### 部署融合

```text
z_neural = 0.50*z(long)
         + 0.30*z(S19_H1P)
         + 0.20*z(v80)
```

仍走同一 `FUSE_KEEP1=True`。候选集在 Stage A 不扩张；若要扩池，另立实验，不能混进神经替换。

### 硬杀门

- H1 单独 Val1000 同式 MRR `<0.780`：kill；`0.780–0.805` defer；`>=0.805` continue。
- 与 long 的组内 median Spearman `>0.94`：无正交性，kill。
- Outer Cell 10 融合相对 current long+v80 的 `0.82125` 小于 `+0.002`：kill；`>=+0.004` 才 promote。
- Fold0_hold 任一点估计 `< -0.003`：kill。
- NP250/RealPop/HardIso 任一出现 `R1Harm>0`：kill。
- T4 新增推理 `>10 min` 或 fallback：kill。
- 80k 训练超过 8 小时未完成：停止全量，不允许“先打包再说”。

## 4. 主备顺序

1. **Primary：`S19-H1P`**。
2. **Cheap fallback：`S18a + 只保留 Stage 3A 过关的物理残差`**。这是最现实的后备。
3. **Arch I-lite 仅条件启动**：只有当 H1 实现阻塞、剩余时间 `>=8h`，且 P_HARD/P_2K 明确显示 Rank 2–5 有可恢复空间时，才训练轻量 SetPool-25S：`d=192, 2 layers, K<=16, P<=64, 20k steps, 5–6h`。否则不碰。
4. **Arch III 永久不启动**。
5. **Arch IV 只做离线 ceiling probe**，不得进入 final path。

---

# Decision 4：`/goal` 执行清单

## Phase 0：冻结与基线，0–20 分钟

- 记录 S12b/S17 notebook SHA、checkpoint SHA、metadata dataset list。
- 确认 `S18a` 只新增 `casmi26-spectrum-model-long`。
- 建立 `cv-v3` run id、固定 seed、parent hash。
- 确认工作区无意外 NIST/METLIN 路径。

Kill：发现 S12b 无法比特级复放、long SHA 不符、dataset 槽位不足，立即停。

## Phase 1：`S18a` staging + unit/no-op，20–60 分钟

- 新建独立 `stage_s18a_long_v80.py`，只调用 Outer Cell 10 patch。
- 静态断言：
  - 39 outer cells；
  - 只有 Cell 10 改变；
  - 无 Frozen Cell 34/40 字样；
  - 无 `long_bundle` 之外的 asset fallback；
  - 21 datasets。
- 跑 CPU fixture：
  - `S18A_LONG_ARM=False` 输出 SHA 等于 S12b；
  - 打开 arm 后 receipt applied，long hash 正确。

Kill：任何非 Cell 10 改变、任何 `pc_lists` 写入、任何 no-op 非 bit-exact。

## Phase 2：CV-v3 与 `S18a` 全门，45–120 分钟

- 写 `eval_cv_v3.py`，先对 S12b 自检，必须复现历史方向。
- 跑 P_CB/P_HARD/P_2K/P_NP1500/HighPeak。
- 生成 S18a score artifact；单独记录模型推理时间。
- 输出五门 JSON 和每折 lift。

Go：G1 零 harm，G2/G3 达 Incubation PASS，G5 不变差。  
Kill：RealPop 点估计 `< -0.002`、P_HARD/P_2K 同时 R2–10 不涨、R1 harm 非零。

## Phase 3：T4 Commit Smoke，约 45–60 分钟

与 CV 预生成并行启动，但绝不调用 `kaggle competitions submit`。

要求：

- `enable_internet=false`；
- long receipt applied；
- `rank1_changed=0`；
- candidate set hash 保持；
- 无 fallback；
- runtime `<75 min`，新增 neural path 不触发 timeout；
- 输出全部 receipts。

Kill：任何 error、fallback、R1 变化、候选集意外变化、time guard 逼近。

## Phase 4：Stage 3A 物理快筛，45 分钟

- MAGMa-v2+ 30 分钟；
- 三个物理单臂 15 分钟；
- 只保留通过 CV-v3 的臂；
- 写入 leave-one-channel-out 结果，防重复消费同一质量/同位素信号。

Kill：物理臂仅在 TruthPop0 有效、RealPop 下降、HighPeak 下降，或与 H1 物理特征相关 `>0.95`。

## Phase 5：H1P 孵化，1–8 小时

- 1 小时：29-adduct alias、4,263-bit FP cache、float64 物理特征 cache。
- 2,000-step smoke：步速、VRAM、NaN、optimizer、checkpoint 完整性。
- 10k pilot：同式 MRR slope、长模型相关性。
- Pilot 绿才启动 80k。
- 训练完成先出 `best_validation_model.pt`，不得用 refit model 做验证。

Kill：2k 步超过 25 分钟、VRAM `>28 GB`、NaN、H1/Long 相关过高、full train 预计 `>8h`。

## Phase 6：S19 集成与 T4 Smoke，1–2 小时

- 先做 `H1P` 单一变量，不叠 MAGMa。
- 过 G1–G3 后再逐个加物理残差，每次都保留 parent hash。
- 最终融合固定为 `0.50 long + 0.30 H1P + 0.20 v80`。
- T4 新增推理计时；所有 fallback 必须 fail closed。

Kill：融合未超过 `S18a` 的 CV 向量、新增推理 `>10m`、R1 harm 非零。

## Phase 7：Codex adversarial review 与 Done Criteria

最终必须同时存在：

- `S18a` 全五门报告；若未过，明确 NO-GO。
- `S19-H1P` 或物理 fallback 的配对报告、OOF/score artifacts、checkpoint hash。
- `w=0` parent SHA-256 完全一致。
- T4 Commit Smoke 100% green，无 missing asset/fallback。
- 所有数据集/权重许可证和 Zero-NIST 清单。
- 400 分子 runtime 记录，总路径仍有 `>=45 min` 恢复余量。
- 不存在 `kaggle competitions submit` 调用记录。
- 若 `S19` 未过门，交付“S18a 保留”结论，禁止为了完成目标硬推弱候选。

**本 `/goal` 的成功定义不是“一定产出 S19”，而是：孵化出一个能拿出证据的 S19，或尽早证明它不值得存在，并把 S18a 的最强安全版本完整留给用户决策。**