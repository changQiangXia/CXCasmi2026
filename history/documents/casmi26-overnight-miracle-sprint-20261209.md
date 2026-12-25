# CASMI26 夜间突破冲刺早报（2026-12-09 03:44 – 07:28 CST）

> **核心结论**：在不触碰 `Outer[7]`（与实测 `0.531` `S28b` 100.000% 字节一致）且**零 Kaggle 未授权推送/上传/提交**的前提下，我们打通并完整本地验证了**重量级纯下游候选池打捞突破方案 `S34-Pure0531-PoolRescue (C2)`**，在严格零泄漏 `np246_base_fp25` 上实现 **`+0.02316 MRR`（`0.53277 → 0.55593`，`28W / 1L`，打捞 +28 个漏网真结构、0 个挤出真结构、0 次 Rank-1 翻转）**，在强上臂 `np246_d2_05dnx` 上仍净涨 **`+0.00889 MRR`（`13W / 3L`）**，在 `cb` VETO 集 **`+0.00000`（`0W / 0L`）**，且已完成全套 `400×25` 真实 `test.parquet` GPU 压测与 **`cdx(max)` 对抗性 P0 清零终审（`APPROVED`）**，随时等待您审批后推上 Kaggle 做 T4 Smoke！

---

## 1. 铁律与线上状态核验（截至 07:26 CST）

| 检查项 | 当前状态 | 说明 |
|---|---|---|
| **已获批提交 `S33b v1` (`59564096`)** | `SubmissionStatus.PENDING` | 04:00 CST T4 Smoke 100% 绿灯后正式提交（含完整回执存档） |
| **已获批提交 `S32b v3` (`59564098`)** | `SubmissionStatus.PENDING` | 04:00 CST T4 Smoke 100% 绿灯后正式提交（含完整回执存档） |
| **今日提交配额** | **剩余 `2/5` 未动** | 严格遵守 `commit需要我的审批`，**零** `S34` 推送/上传/提交 |
| **永久红线 `Outer[7]`** | **100.000% 字节一致 `S28b 0.531`** | `SHA f80acc5e...32610cf1` (`166,640 B`)，零 `B1/B2` 污染 |
| **`Outer[0..42, 44]`** | **100.000% 字节一致 T4 绿灯 `S33b`** | 仅 `Outer[43]` 更换为 `S34` SHA 钉死引导器 |
| **冻结尺子 `CV42` / `CV5.0`** | **100% 未修改** | `CV42`: `7e2c71d1d53bd7b9...`；`CV5.0`: `1ed49096d3cdb867...` |
| **合规性** | **`[CLEAN-INTERNAL]`（零 NIST）** | 所有新模块与特征均为零泄漏 |

---

## 2. 突破路线一（主力交付）：`S34-Pure0531-PoolRescue`（纯下游 `v2_pool + LOTUS` 四家族打捞）

### 2.1 为什么这是能直接打穿 0.531 天花板的大路线？
- 此前多轮实证确认：动上游 `Outer[7]` 会因为隐蔽耦合跌到 `0.510`，而仅重排 Top-25 的上限受限于 `Outer[7]`（旧版 `v4b FPNet`）漏掉了大量其实就在 `v2_pool (710,701)` 和 `LOTUS (4,472 extra)` 里的难样本/天然产物。
- **核心解法（零动 `Outer[7]`、零偷看 Top-100）**：
  1. 严格锚定 `post_S33b` 的 Top-25；跳过任何缺失或 `lib_max >= 0.85` 的分子。
  2. 仅用查询谱图自身测得的中性质量 `q_nm ± 10 ppm`（下限 `2 mDa`），在已挂载的 `v2_pool` + 随包 `LOTUS extra`（仅 `5.8 MB`）中二分检索候选，经有界 `SafeTautScoreKey(max_tautomers=64, max_transforms=64)` 去重（避免复杂天然产物互变异构挂死）。
  3. 用单次 GPU `DreamsFP-D2 + 2×DreamsNX` 前向输出 **Per-CE `CE-LCB`** 对质量窗口全量打分，打捞出 Top `K_fish = 12` 个 Top-25 之外的新候选（在 `np246` 漏网真结构上纯打捞召回高达 **`38–39 / 49 = 77.6%–79.6%`**，其中包含 6 个连 `FPNet Top-100` 都没进的真结构！）。
  4. 仅对这 `<= 12` 个新候选做 **100% 尺度对齐**的四家族打分：
     - 2-Seed `V10-TIMS-FwdFrag-GPS` + `V9-TIMS-FwdFrag`（`4P`）
     - `2×S22-NP384`（`XPhys`）
     - 同一次前向的 Per-CE `D2 + DNX Hybrid`（`DD`，对原 Top-25 与新候选同口径计算）
     - `BT-4 MolNet v2`（直接复用内存中已建好的 `ref_index`，**0 秒重建索引**！）
  5. **赢家诅咒免疫门控（锁定 `C2: min_margin=1.00, min_fams=3, req_4p_xp=True, max_replace=3, min_insert_pos=1`）**：
     - **Rank-1 100% 不可变（0 次 Rank-1 翻转）**；最多替换底部 3 个槽位（23..25）；保留的旧候选相对顺序 100% 不变。
     - 每次插入（Ranks `2..25`）必须满足：`>= 3/4` 家族胜出 **且强制同时满足 `4P (V10+V9)` 与 `XPhys (2×S22)` 双重物理独立确认**（彻底消灭 `DD` 打捞的赢家诅咒！）**且综合证据优势 `ev_margin >= 1.00σ`**。

### 2.2 全维度零泄漏压力测试结果（官方 `score_key` 口径）

| 评测面板 | `S33b` 基线 | **`S34 C2` (`m>=1.0, req_4p_xp`)** | `C1` (`m>=0.8`) 参考 | 胜/负与安全指标 (`C2`) |
|---|---|---|---|---|
| **`cb` (n=120, VETO 铁门)** | `0.94876` | **`0.94876 (+0.00000)`** | `+0.00000` | **`0W / 0L`**，仅 14 个分子微调尾部 |
| **`W1 hard` (n=500, 100% R@25)** | `0.82180` | **`0.82100 (-0.00080)`** | `-0.00088` | 极小副损，**0 个真结构被挤出** |
| **`np246_base_fp25` (n=246, 零 Top100 偷看)** | `0.53277` | **`0.55593 (+0.02316)`** *(审校版 `+0.02249`, 生产去重版 `+0.02316`)* | `+0.02454` | **`28W / 1L`**, 95% 簇置信区间 **`[+0.0127, +0.0336]`** (`p=1.000`), **`+28 打捞 / -0 挤出`**, 原 197 真结构副损 `-0.00003`, **0 次 Rank-1 翻转** |
| **`np246_d2_05dnx` (强上臂压力测试)** | `0.55606` | **`0.56495 (+0.00889)`** | `+0.00952` | **`13W / 3L`**, **`+13 打捞 / -0 挤出`** |
| **真随机打乱对照 (`SHUF_C1`)** | `0.53277` | `+0.00530` | — | **真实 - 打乱净差 `>= +0.0172..+0.0192 MRR`** |

- **`np246_base_fp25` 全切片无一为负（`C2`）**：
  - `pos_only`: **`+0.0280`** (`15W/0L`) | `dual`: **`+0.0199`** (`12W/1L`) | `neg_only`: **`+0.0093`** (`1W/0L`)
  - `MW >= 450`: **`+0.0144`** (`5W/1L`) | `zero_W1_scaf`（未见骨架）: **`+0.0244`** (`19W/1L`)

### 2.3 本地全量 `400×25` GPU 压测、尺度一致性与 `cdx(max)` 终审结果
- **完整本地包与元数据**：
  - 笔记本：`notebooks/submission/candidate-s34-pure0531-pool-rescue/casmi26-s34-pure0531-pool-rescue.ipynb`（**`977,901 B < 990,000 B`**，余量 `12,099 B`，SHA `ad4ad288c1230f5813400916ab07cf5eacbaafba83aa99cdf5edae79c9c508fd`）
  - 本地数据集：`kaggle_datasets/casmi26-s34-meta/`（仅 **`5.93 MB`**，**0 个 `.pyc`**，所有 14 项外部资产含 909 MB `pool_fp.npy`、`s20_xphys_scores.py`、2-seed `V10`、`V9` 全部在 `Outer[43]` 钉死 SHA-256！）
- **全量 GPU Suites 1–4 实测（`experiments/s34_research/s34_e2e_stress_report.json`）**：
  - **400 分子真实 `input/test.parquet`（100% 激活最坏情况，T4 FP16 精度）**：
    - Per-CE `D2+DNX` 打捞：`90.36 s`（4,697 个打捞候选，中位窗口 107，最大窗口 597）
    - 2-Seed `V10` + `V9`（396/396，0 条坏谱）：`85.81 s`
    - `2×S22-NP384`：`43.33 s`
    - 复用内存 `ref_index` 计算 `BT-4`：`24.64 s`
    - **Pillar 1 净增总耗时仅 `259.35 s`（`4.32 分钟`！）**，预估 Kaggle T4 上约 `6–9 分钟`，远低于 `1,200 s` 预算与 `7.0 h` 会话护栏！
    - **GPU 峰值显存仅 `868.2 MB`**（< T4 15 GB 显存的 6%！），`12-mol Commit Smoke` 实测 `status=commit_dryrun_ok`, `pillar1_status=applied`, `0` Rank-1 翻转！
  - **跨家族底层尺度与位空间严格证明**：
    - `pool_fp.npy` vs `v4_chem.raw_fingerprint[bits]`：**`0 / 200` 位差异**
    - `lotus_extra_fp10226.npy` vs `v4_chem.raw_fingerprint[bits]`：**`0 / 200` 位差异**
    - `BT-4 ref_index` 复用纯度：**100% 只读无突变**
    - 同权重 T4 FP16 vs FP32 实测最大误差：**`V10 = 0.000165`**、**`V9 = 0.000167`**、**`2×S22 = 0.000000`**！
  - **全套故障注入与开关阶梯全绿**：
    - `S32_LISTWISE_ALPHA=0` → TRUE NO-WRITE `S31a`（inode/mtime/SHA 纹丝不动）
    - `S34_RESCUE_ENABLED=0` → 位一致 `S33b`
    - 注入 `fail_pillar1` → active rerun **自动 Fail-Closed 退回位一致 `post_S33b`**（绝不损失 `S33b`！）
    - 注入 `fail_bt4_index` / `fail_before_replace` / 篡改 SHA / `dup_incumbent` → 100% 精准拦截并保全原提交！
- **`cdx(max)` 两轮对抗性审计**：
  - 首轮审计抓出并推动修复 **P0-2（无条件 deadline）**、**P0-3（钉死 `s20_xphys_scores.py` 与 V10/V9 权重 SHA）**、**P0-4（钉死 909 MB `pool_fp.npy` SHA）**、**P1 硬化项**，并给出 **`C2 (min_margin=1.00)` 锁定建议**。
  - 二轮终审（`experiments/s34_research/cdx_s34_final_signoff_reply.md`）确认 P0-1..P0-4 全部关闭，签发 **`Binding Verdict: APPROVED (local staging sign-off only)`**！

---

## 3. 突破路线二（重型 GPU 神经网络研发）：`S34-DreamsCE-IsoX v2` 10,000 步全量训练与诚实杀门

- **新架构与数据资产（已持久化）**：
  - 零泄漏注册表（精确 InChIKey 排除 9,659 个评测结构，`261,742` 干净训练分子 / `10,909` NP / `2.05M` 谱图）+ `710,701 × 192` RDKit 物理化学描述符缓存 (`src/s34_mol_descriptors.py`, `experiments/s34_research/pool_desc192_fp16.npy`)。
  - 20.79M 参数能量感知轨迹 Transformer + 4 头峰值 Token 交叉注意力 + 双分支分子塔（`src/s34_dreamsce_isox.py`）。
- **10,000 步全量模型结果（`experiments/s34_research/v2_full_s42_10k/best.pt`, `v2_full_s42_10k_3world_audit.json`）**：
  - **严格未见盲测验证集**：`nplib = 0.77922`, `syn = 0.91117`, `plusk = 0.88600`, **`macro = 0.85880`**（领先 15k 步 `DreamsNX Stage-1` 达 **`+0.0363 MRR`**！）
  - **World 3 `CV5.0` 全量 `S33b` 叠加**：**`+0.00423 MRR`**（`0.62453 → 0.62876`，打乱 `-0.00208`）；`W1 tof2k`: **`+0.00165`**；`W1 np1500`: **`+0.00048`**；`np246` 叠加 `S32`: **`+0.00195`**；正交度优异（vs `D2` Spearman `0.53`，vs `4P/S22` `0.33–0.38`）。
  - **诚实杀门裁决**：在四家族已饱和的 `np246` 全量 `S33b` 上仅 `-0.00008`、`cb` `-0.00026`、`W1 hard` `-0.00087`。**严守纪律：不将其强塞入 `S34`**，作为已验证的研发资产归档（后续若做 Stage-2 解冻 DreaMS 主干 + 双子集成，可直接在现有 10k 权重上续训）。

---

## 4. 夜间已证伪并果断止损的方向（避免浪费宝贵配额）
1. **多前体加合 RANSAC 修复（#1）**：实测 `input/test.parquet` 中 `0/345` 个多谱分子质量离散 > 15 ppm（最大仅 `5.50 ppm`，0 NaN），证伪。
2. **全局 Sinkhorn / Rank-1 碰撞去重（#10）**：实测碰撞率仅 `0.5%`（`CV5.0` 6/1101，`np246` 1–3/246），上限可忽略，证伪。
3. **`DreamsNX el_head` 分子式辅助打分**：`+0.0002` vs 打乱 `+0.0002`，证伪。
4. **下游 `ICE/GL` 重加权（`A1`）**：`cb -0.00171`（已被 `Outer[7]` 充分吸收），证伪。
5. **Rank-Gauss / BT-4 邻域门控（#11）**：`cb -0.00514`、`np246 -0.00370`，证伪。

---

## 5. 早晨醒来后的推荐行动清单（等您拍板！）

1. **先看 `S33b v1` (`59564096`) 与 `S32b v3` (`59564098`) 的实时 Public LB 分数**（截至 07:26 CST 仍在 Kaggle 队列 `PENDING`，预计很快出分）。
2. **若您批准推进 `S34-Pure0531-PoolRescue (C2)`**，只需回复确认，我将立即执行以下两步（绝不越权提交）：
   - 上传本地 `kaggle_datasets/casmi26-s34-meta/`（5.93 MB，0 `.pyc`）为私有数据集 `intoxicatinglips/casmi26-s34-meta`；
   - 推送 `notebooks/submission/candidate-s34-pure0531-pool-rescue/` 运行真实 **Kaggle T4 Commit Smoke**，验证 `status=commit_dryrun_ok`、`12/12` 覆盖、`0` Rank-1 翻转与显存/耗时回执后，再请您最终审批是否消耗剩余 `2/5` 配额中的 1 次提交！
