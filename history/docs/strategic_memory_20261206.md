# Enveda CASMI 2026 — 核心思考与战略决策持久化快照（2026-12-06）

> **2026-12-12 Gemini 28-lever brief**：原文与一手来源审计已固化到
> `documents/casmi26-gemini-28-levers-raw-20261212.txt` 和
> `documents/casmi26-gemini-28-levers-audit-20261212.md`。原文作为假设库，
> 不直接视为已验证结论；其中 MIST-CF formula `50.5%/73.2%` 已纠正为
> train-sample 数字，test-only 实际为 `66.5%/84%`。

> **2026-12-12 Gemini Round-2 18-direction audit**：原文、同折实验、
> 静默回退审计与剩余方向分级已固化到
> `documents/casmi26-gemini-round2-18-direction-audit-20261212.md`。
> 本轮 Top-K 稳健 gate、Top-8 medoid 硬门槛/特征、hard-isomer tie-breaker
> 均被证伪；E1 多谱特征 standalone 低于 MDE；单向 uniqueness 为 no-op；
> `+1.00335 Da` 同位素碰撞机制成立但分数增益不足；Soft-Tversky 的强信号
> 来自非 fold-safe `ab` checkpoint，合法 `f0` 全负。S52a hidden rerun 的
> `try/except` 可在异常时保留 0.532 且不写 `s39_overlay_audit.json`，
> 因此必须用输出审计确认 overlay 真正生效。未上传、未推新 Kernel、未提交。

> **2026-12-12 收官前纯净度与 fail-safe**：按原始 S38/S39 fold identity
> 反查，690 个 S52a 诊断分子中 689 个属于 fold0 validation、0 个属于
> f1–f4 训练集、1 个未进入训练缓存；C01 主表未发现 upstream 泄漏。
> 本地 per-molecule fail-safe 模块已通过陌生 ID/空谱/单峰/注入异常测试，
> 且 400 分子候选列表与 S52a 字节一致。完整记录：
> `documents/casmi26-endgame-failsafe-and-purity-20261212.md`。
> 本地 S52b 候选包 `experiments/s53_candidates/casmi26-s52b-0532-wholedb-failsafe`
> 与 `datasets/casmi26-s52b-failsafe-guard` 已构建，状态仅为
> `LOCAL_READY_PENDING_APPROVAL`；未上传、未推送、未提交。
> 两个远程 commit 实际为：control `COMPLETE`、S52a `ERROR`。S52a 失败根因是
> base `find('pool_meta.parquet')` 被更短的 S39 `pool_911k` 路径抢占，导致
> base PubChem 缺少 `fp_bits.npy`，随后 `train_structs.parquet` 缺失；S52b 已
> 加入运行时 v2-pool 路径保护并通过单元测试。

> **更新时间**: `2026-12-11 23:29+08`
> **当前状态（2026-12-11）**: S40c/S40d 已本地孵化；约 `2` 发线上 GPU 额度剩余；S39 bundle 已上传且 Kaggle 状态为 `ready`，kernel 尚未 push，Shot #1/#2 与旧候选保持原样。后续 push/submit 仍需用户明确批准。
> **历史状态（2026-12-07 12:27）**: 当日 `2/2` 提交已全部出分，恢复**绝对提交冻结**。
> **历史最高实证公榜上下文（截至 2026-12-07）**: **`S12b = 0.526`**（Ref `59377946`，Zero-NIST）；**线上因果证明**：`S21 v2 (59458787) = 0.508` vs `S20a v1 (59456704) = 0.501` → **我方自研 `2×S20-XPhys-Fwd384 + C1-Guarded R1` 单模块线上实证因果净增 `Δ_add = +0.007`**；公开天花板 `0.527`（`kozykappa/dennis6886/ozertuu` 三者等价 = `jnliang e160 + TOP_NEIGHBOURS=12`）；终榜 `2026-12-14 23:59 UTC`。
> **本地算力与环境**: `NVIDIA GeForce RTX 4080 (32,760 MiB VRAM)`；建模/验证解释器 `.mamba-repro312/bin/python`；Kaggle CLI `.mamba-kaggle/bin/kaggle`；严格 **Zero-NIST** & 离线复跑（`enable_internet: false`, T4 `<= 8.5h`）。

---

## 一、最新联合共识裁决（四大核心结论）

### 1. Wave 8–9 连续失血根因已彻底闭环，FIORA 路线全线永久止损
- **公榜单调崩盘序列**：`S12b = 0.526`（零 FIORA, `KEEP1`） → `S15c = 0.521 (-0.005)`（加 FIORA-OS + **破 `KEEP1` 的 Y2 门控**） → `S16a = 0.510 (-0.011)`（+ VT Dual-FIORA `0.35/0.35`） → **`S16b = 0.503 (-0.018，较 S12b 暴跌 -0.023)`**（+ PubChem Top-100 Dual-FIORA `0.08/0.08`）；`S16c2` 仍 `PENDING`。
- **关键实证根因**：
  - `S16a` 在公平基线 [vt0_fair_350_fiora_report.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/vt0_fair_350_fiora_report.json) 上真实收益为 **`-0.00033`（`35W/74L`，胜率仅 `32.1%`）**，却在 smoke 上强翻 **`3/12 (25%)`** VT Rank-1 与 `11/12` Top-4。
  - `S16b` 在 [000-wave9-pubchem-receipt.json](file:///root/autodl-tmp/enveda-casmi-2026/remote_outputs/s16b_v1/000-wave9-pubchem-receipt.json) 中从 `ext_pc` 捞入 34 个候选但 **`0` 个进入 Top-5 或 Rank-1**；那 **`3/12 (25%)`** PubChem Rank-1 翻转与 `10/12` Top-5 改动全部是 FIORA 乱洗原有 Top-25 领跑者，导致 `p['pc_fz']` 与 Frozen Cell 43 `promotion_evidence['S']` 语义撕裂并污染 Cell 41 `ICE+GL`，同时带 `6.23s/mol`（隐藏集 `+26–41.5 min`）逼近 `6.5h/7.5h` 硬护栏；且本地 `RealPop` 早已亮黄红灯（`+0.0019, CI=[-0.0143, +0.0178]`, `Tail10-25 = -0.0001, 0/5 folds`）。
  - `Cold-Decoy Seed-42` 在单模评测有效，但 Gate 2 融合失败且协变量硬编码 `"instrument": "HCD"`，无法在 timsTOF + 强流行度底座上产生净增量。
- **制度教训（Self-Audit Capture）**：Wave 9 签字时被合成 `TruthPop0 (+0.0709)` 诱导，违背了 12/05 已立下的 `rank1_changed == 0` 铁律与 `RealPop` 否决权。

### 2. 对 `S17-v10 v5` 的一致安全裁决：`NOT GO` → `SPLIT-ABLATE`
- `S17-v10 v5` 已在 Kaggle T4 通过 100% 绿灯 Commit Smoke（`46.3 min`，4/4 receipts `applied`，`_isolated_v4_casmi` 彻底修复了 V3/V4 `casmi` 命名空间冲突）。
- **但 Claude 与 Codex 独立审计均一致判定：禁止原样提交 `S17-v10 v5`！**
  - **原因 1**：捆绑了 3 个变量（`long+v80` + `pc_runner D2` + `Cell 40 DreamsNX`），违反单因素归因。
  - **原因 2**：`Cell 40 DreamsNX` 在 [000-wave10-pubchem-receipt.json](file:///root/autodl-tmp/enveda-casmi-2026/remote_outputs/s17_v10_v5_smoke/000-wave10-pubchem-receipt.json) 上复现了与 `S16b` 完全相同的 **`n_changed_r1 = 3/12 (25%)`** 无保护 PubChem Rank-1 翻转（`n_r1_protected_rel150 = 0`，未保护 `S>6 & pop>=5` 晋升）与 `43` 个 `ext_pc` 注入。
  - **原因 3**：在密封锁盒 [w10_s1_ens2_LOCKBOX_sealed20_wave10_sockets_report.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/w10_s1_ens2_LOCKBOX_sealed20_wave10_sockets_report.json) 上，`Prod+0.50D2 (no DNX)` 在 `fp_only` 猛涨 **`+0.07251 (P=1.000)`** 且 `v10_prior` 零伤（`0.00000`），而再叠 `VM(0.35) DNX` 在 `fp_only` 反跌 **`-0.00304 (P=0.470)`**、`v10_prior` 仅 `+0.00093 (P=0.637)`；相比之下 `long+v80 (0.65/0.35)` 在 `Val1000` 净涨 **`+0.07757 (237W/59L, P=1.000)`** 且零风险。

### 3. 贯穿我方 21 发 + 公开 1,071 版 + Dec 1–6 前沿的五大实证规律
1. **确定性与噪声地板**：`64/68 (94.1%)` 同码重跑差值为 `0.000`；`n_pub ≈ 124–132`，1 个 Rank-1 分子 `≈ 0.0076–0.0081`，1 个 R2↔R1 互换 `≈ 0.0038–0.0040`。
2. **Rank-1 极端不对称律（`KEEP1` 生死线）**：我方全部 3 次本地带 receipt 创新高（`S1-v2 0.523`、`S2-v2 0.524`、`S12b 0.526`）均 `rank1_changed == 0` 且 `exact_candidate_set_preserved == True`；全部 **14/14 次 `<= -0.005` 跌幅**均动了 R1 或破坏候选集/上游门控；公开 1,071 版高分前沿 `rerank_protect_gate` 大跌（9 次）多于大涨（7 次，最惨 `-0.057`）；就连 `jnliang 0.526` 的最终 6 路融合 Step 6 也写死 **`FUSE_KEEP1 = True`**。
3. **高夏普上分源泉（公开前沿 `parent >= 0.45`）**：
   - **正演裂解/模拟器（`forward_sim_n1_ice_gl`）**：`n=21`，均值 **`+0.0035`**，8 次大涨、**0 次大跌、0 次灾难**（`N1 challenger` 跨双底座稳拿 `+0.008/+0.008`）；
   - **不毁旧列表的候选召回（`candidate_pool_recall`）**：`n=74`，均值 `+0.0015`，12 次大涨、**0 次灾难**；
   - **无约束神经重打分（`neural_or_ranker`）**均值 **`-0.0051`**（最惨 `-0.124`），**超时/误关阶段（`runtime_or_disable_bug`）**均值 **`-0.0062`**（3 次灾难）。
4. **本地 CV-vs-LB 符号倒挂根因**：`P_CB_Unweighted` 本来与 LB 正相关（`tau_b = +0.285, rho = +0.349`），但 **MaxEnt 重加权**把 `P_CB` 的 `ESS` 压到仅 `20.91`，数学上抹平了 `r1_harm`、放大了弱代理底座的假 `r1_net`，导致全部 4 个 MaxEnt 面板反相（`tau_b = -0.129 ~ -0.319`）。跨全部面板唯一稳定负信号是 **`r1_harm` / `r1_flip_rate`**（`rho = -0.61 ~ -0.67`），需与未加权多面板 `r2_10_lift > 0` 强绑定使用。
5. **合规边界核验**：经官方 `discussion/745072` 确认，宿主 David Healey 明确 `train.parquet` 可视同开源使用，基于 `train.parquet` 的非商业衍生模型允许使用；严格禁止任何 NIST 数据，并坚持离线无网复跑。

### 4. 对 `jnliang 0.526`（8 份自研源码逐行拆解）与三轮可行性辩论的核心启发
- **`jnliang 0.526` 真正值钱的 5 大技术资产**（已全部下载解码于 `experiments/public-intel/jnliang_0526_deep_study/`）：
  1. **`magma_v2_kit.py`（583 行）**：`1.8 ms/mol` 纯 Python 96-bit 位掩码 `O(1)` BFS 物理断键引擎；
  2. **`v6_phys_kit.py`（607 行）**：FP32 `15.6 mDa` 质量亏损傅里叶编码 + Kendrick CH2 相位 + 23 直接 + 23 级联中性丢失 RBF + 24 加合物；
  3. **`v7_xinst_kit.py` + `v7_crossphys_kit.py`**：训练期 GRL 仪器域对抗 + 零初始化双向 `Peak↔Atom` 交叉注意力；
  4. **`v10_fwdfrag_kit.py`（825 行）**：21.3M Hybrid GPS + 14 通道原子门控重排 + 可微 Stevenson 规则 + `3 mDa` 合并损失（100% 生成式正演）；
  5. **`v11_isomer_crossphys_kit.py`（974 行）**：~12.3M 多谱 `M=4` 跨 CE/跨极性 Peak Transformer + `<0.5 ms/batch` GPU 8 通道保留/丢失取代基物理图 + 3 层双向 `Peak↔Atom` 交叉注意力，严格在真实同式异构体上训练（注：**不做候选间 Set-Attention**，且在 `cell36` 最终融合严格遵守 **`FUSE_KEEP1 = True`**）。
- **三轮可行性辩论已验证的隐藏金矿与地雷**（详见 `documents/casmi26-codex-debate-r1/r2/r3-*.md`）：
  - **真金矿**：现有 `long/v80/features.py` 将 **`469,608 / 2,539,608 (18.49%)` 训练集谱图与全部 31 条测试集 `[M+CH2O2-H]-` 谱图全部归零映射为 `UNKNOWN=0`**！升级 **29-adduct 词表（覆盖 `99.962%`）+ 4,263-bit `H1-MultiFP`** 属实打实的上游表征硬缺口。
  - **已证伪地雷**：`H5` 杀掉（`pool_meta.key` 与 `chem.score_key` `0/5,000` 不匹配）；**Rank-Only Fusion 致命**（NP250 Top-25 暴跌 `-0.03738 MRR, P=0.0010`）。

---

## 二、铁律：防自欺「五道一票否决门禁」与永久封杀清单

### 五道一票否决门禁（历史回测可 14/14 拦下全部暴跌，3/3 放行全部真赢家）
1. **Rank-1 硬不变性**：所有后置重排与外挂必须 `rank1_changed == 0`、`r1_harm == 0`；改写上游 `pc_lists` 必须锁死 `pc[0]`（或同时保护 `S>6 & pop>=5` 与 `rel>150` 两类晋升）并审计 `R1_flip_rate`。
2. **`RealPop` 一票否决权**：必须双世界评测（`RealPop` + `PureMS2/TruthPop0`），**`RealPop` 点估计必须 `>= 0` 且 95% CI 下界受控**，严禁用 `TruthPop0` 掩盖 `RealPop` 红灯。
3. **无加权多面板 R2–10 正增益**：至少 2 个独立未加权面板（`P_HARD`, `P_2K`，并以 `P_NP1500` 防退化）满足 `r2_10_lift > 0` 且 `>= 4/5` 折为正；**永久废除 MaxEnt 综合分选模**。
4. **单因素归因 + 强制零权重哈希**：单次提交只测 1 个主变量，必须先过 `w=0` 比特级 SHA-256 恒等测试。
5. **隐藏集时耗硬预算**：新增模块按 `400` 分子外推总墙钟 `<= 10 min`，绝不压迫 `ANALOG_MAX_HOURS = 6.5h` / `TIME_GUARD_HOURS = 7.5h`。

### 永久封杀清单
- ❌ FIORA 全系列路线（`S15c -0.005 / S16a -0.011 / S16b -0.018` 三连败）
- ❌ 无保护改写 `pc[0]` / 撕裂 `pc_fz` 与 `promotion_evidence['S']`
- ❌ 多变量捆绑盲投（`S16c2`、`S17-v10 v5` 原版）
- ❌ MaxEnt 总分选模、`TruthPop0` 单边背书、Rank-Only Fusion
- ❌ `Bio-prior` 主加权、`DreaMS-v5`、`two-isomer tanh`、无 PPM 过滤召回、`1/(rank+1)` 丢连续分、`adduct_smarts` 反号特征、`H5`

---

## 三、终局 8 天（Dec 6 → Dec 14）优先级路线图

| 优先级 | 路线 / 任务 | 核心依据与防翻车护栏 | 目标里程碑 |
| :---: | :--- | :--- | :--- |
| **P0** | **拆分 `S17` 第一发：`S12b (0.526) + long+v80 (0.65/0.35)` 纯单因素版** | `Val1000` `+0.07757 (237W/59L, P=1.000)`；公开已有 `0.522→0.524` 实证；零 Cell 40 改动、零 R1 风险、零超时风险 | 稳破 `0.528–0.531+`（先 commit smoke，经用户批准再投） |
| **P1** | **拆分 `S17` 第二发：`pc_runner DreamsFP-D2 (0.50)` + 硬锁 `KEEP_PC_R1`（不含 `Cell 40 DNX`）** | `LOCKBOX fp_only +0.07251 (P=1.000)`、`v10_prior` 零伤、`11.89s/12mol`（全集 ~6m）；仅测 `D2`，剥离 `Cell 40 DNX` | 验证纯上游 PubChem 检索增益 |
| **P2-A** | **跨家族正交堆叠：`MAGMa-v2`（`1.8ms/mol`）+ `V10/V11` 物理正演/异构体交叉注意力 × 我方 `S12b+long` 底座** | 紧扣规律 3（正演物理在公开前沿 `0` 大跌、最高夏普）与规律 2（严格 `FUSE_KEEP1=True` 仅融 Ranks 2–25） | 冲击 `0.533–0.540+` |
| **P2-B** | **自研硬核上游升级（本地 RTX 4080 32GB）：29-adduct（99.962% 覆盖）+ `H1-MultiFP` (4,263-bit) / 同式硬异构体交叉注意力** | 直击 `18.49%` 训练集与 `31` 条测试 `[M+CH2O2-H]-` 归零硬伤，打造真正独有的上游表征差异化 | 突破公开天花板，冲击 `0.540–0.548+` 金牌/Top-10 |
| **P3** | **终榜双轨封版（Dec 13–14）** | **1 发最强全证据综合版** + **1 发零流行度纯 MS2 堡垒版（`S1-v2/S14c` 系升级）**，全链路离线回归验证 | 锁死私榜防流行度漂移 |

---

## 四、九大底层技术突破与数据实测新金矿（2026-12-06 18:45 追加持久化）

结合用户 9 点深度思考与对 `input/test.parquet`（`1,213` 行、`400` 分子、`12` 列）及 `jnliang 0.526` 8 份源码的直接探针复核，固化以下可落地的高杠杆技术蓝图：

1. **设计优先 + 外科手术式拼装**：每次仅动 1 个接缝；上游改写 `pc_lists` 必锁 `pc[0]` 或双保 `S>6 & pop>=5` 与 `rel>150`；强制 `w=0` 比特级 SHA-256 同构测试；杜绝 `pc_fz` 与 `promotion_evidence['S']` 语义分裂。
2. **紧致非自欺验证套件 `CV-v3`（最优先基础设施）**：永久废除 MaxEnt 综合分，改用四维门控向量（`r1_harm / r1_flip_rate` + `RealPop` 真实底座 ΔMRR/95% CI 一票否决 + `PureMS2` 去流行度 ΔMRR + 未加权多面板 `r2_10_lift`）+ 新增高密峰同式硬异构体盲测锁盒 `HardIso-HighPeak`（`n_peaks >= 150` 对齐测试集中位 `230`，`max_Tanimoto ∈ [0.60, 0.85]`）。
3. **运算精度与质量亏损盲区**：
   - `test.parquet` 原始 `ms2_mzs` 为 `float64`；`FP16` 在 `500–1000 Da` ULP 高达 `0.5–1.0 Da` 彻底毁灭质量亏损；`v6_phys_kit.py` 先转 `float32` 再算 `md/kmd` 存在高倍频相位舍入风险。**铁律：必须在 `float64` 下先提取小数部分 `md = mz - round(mz) ∈ [-0.5, 0.5]` 再计算高倍频傅里叶特征**。
   - `v6` 的 `15.6 mDa` 上限仍看不清关键元素双峰：`test.parquet` 中相邻 `< 15.6 mDa` 峰对占 **`34.23% (136,765/399,494)`**，其中 **`1,965` 对双峰强度均 `>= 1%`**（如 `CO vs N2 = 11.2 mDa`、`O vs NH2 = 9.3 mDa`、`13C vs 15N = 6.3 mDa`、`C3 vs H4S = 3.4 mDa`）。将 `float64` 傅里叶扩至 `k = [1..256]`（`~3.9 mDa`），并新增 **多基 Kendrick 亏损（`O`, `H2O`, `H2`, `C2H2O`, `C6H10O5`）+ 氮规则奇偶特征**。
4. **超越 `V7` 的多源 GRL + 真物理信噪比质量门控**：
   - 将 `log10(base_peak_intensity)`（测试集 `p05=4,459` vs `p95=17,594,104`，**`4,000` 倍动态范围**）、`n_peaks_raw`、`is_stepped_ce` 直接喂入质量门控（`V7` 未输入 `BPI`）；
   - 将二元 `is_tims` GRL 升级为 **多库 `ingest_lib` + `instrument_type` 对抗 GRL**；
   - 用**通道级门控 / 跨谱 Token 交互**替代标量加权平均，保留 `20 eV` 母核、`60 eV` 芳环与正负极性互补信息。
5. **96-bit 位掩码断键引擎（`magma_v2_kit.py`）实用路线**：先外科移植（0 训练、`1.8 ms/mol`、纯物理 Zero-NIST），并做 30 行高杠杆纯物理升级：① 取消 `n > 96` 硬截断（放宽至 `128–160`）；② **候选集内 TF-IDF 差异化诊断峰加权** `IDF(peak) = log(1 + K / count_explained(peak))`（专杀 25 个同式位置异构体共享公共峰）；③ 补齐 `[M+CH2O2-H]-`（测试集 31 条）脱甲酸规则与 `±1H/±2H` 氢转移约束。
6. **100% 生成式前向 MS/MS 模拟器超越 `V10` 的三大创新**：① **原生 Stepped-CE 联合预测**（对占测试集 `24.6%` 的 `[20,40,60]` 谱并行预测并在概率层融合）；② **生成重建 + 24,525 组真实同式异构体对比排序双目标联合训练**（`L_gen + λ · L_isomer_margin`）；③ **非对称缺失峰惩罚（Missing-Peak Residual）** 拆解为 `explained_obs + phantom_pred_penalty + high_mz_backbone_sim`。
7. **注意力机制四大深层优化方向（超越 `V11`）**：
   - ① **Candidate-Set Listwise 差异注意力**：跨 Top-25 候选交互逐峰匹配矩阵 `(K, P)`，直接聚焦“仅 A 解释而 B 不解释”的差集峰；
   - ② **Evoformer 风格 `P × P` 精准质量差 2D 偏置**：在 `float64` 下计算 `|mz_i - mz_j|` 关键中性丢失 RBF 与 `log(|Δm|)` 注入 Peak Self-Attention，原生推理级联裂解树；
   - ③ **跨 CE 碎裂演化曲线注意力（Breakdown-Curve `20→40→60 eV`）**：利用测试集 **`262/400 (65.5%)`** 分子同具阶梯+单能量谱的结构，按同 `m/z (±5 mDa)` 对齐跨 CE 强度斜率 `dI/dCE`；
   - ④ **Peak-to-Bond 断键界面交叉注意力**：投影 `(P, F) → (F, E_cut)` 锚定具体裂解化学键。
8. **输入端 5 个全网白白丢弃的真实物理金矿（除 `18.49%` 训练集 & `31` 条测试 `[M+CH2O2-H]-` 归零外）**：
   - ① **母离子上方同位素峰（`mz > prec + 0.5 Da`）**：`58.2%` 测试谱含此类峰（均值 `9.04` 根），其中 **`879` 条含真实 `M+1 (13C, +1.00335 Da)` 峰（中位相对强度 `0.904%`）**、**`830` 条含 `M+2 (13C2/34S/37Cl)` 峰**——先提取 `I(M+1)/I(M)`（直测碳原子数 `n_C`）与 `M+2` 偏移（直测 `S/Cl/Br`），再过滤碎片峰！
   - ② **`base_peak_intensity` 与双极性酸碱电离比**：`97/400 (24.2%)` 双极性分子 `log10(BPI_pos / BPI_neg)` 跨越 `0.15` 到 `2.78`（`600` 倍酸碱电离效率差），提供零泄漏官能团判别信号；
   - ③ **Stepped-CE 完整表达**：`298/1213 (24.6%)` 为 `[20,40,60]`、`262/400 (65.5%)` 分子兼有阶梯与单能量谱，必须拆为 `[ce_min, ce_mean, ce_max, ce_span, is_stepped]`；
   - ④ **两段式物理去噪与分层保峰**：测试集峰数 `p50=230, p75=443, p90=712, max=3259`，相邻 `<15.6 mDa` 峰对里 `55.6%` 为 `<0.001` 微弱肩峰——先做 `<3 mDa` 强弱肩峰质心归并（保留双强 `>=1%` 真双峰），再按低/中/高 `m/z` 分区保底 + `log1p(rel_int / 1e-4)`；
   - ⑤ **多加合物亚 ppm 中性质量交叉锁定**：`27.0%` 测试分子有多加合物（如 `m_005e53` 正负偏差仅 `0.4 ppm`），可精确收窄候选分子式质量权重。

---

## 五、关键档案索引（持久化路径）

- 完整已出分联合调研报告：[casmi26-joint-scored-models-laws-and-lessons-20261206.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-joint-scored-models-laws-and-lessons-20261206.md)
- 机读战略状态快照：[strategic_state_20261206.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/scored_postmortem_20261206/strategic_state_20261206.json)
- 全部 22 次 Kaggle 提交实时账本：[our_kaggle_submissions_live.csv](file:///root/autodl-tmp/enveda-casmi-2026/experiments/scored_postmortem_20261206/our_kaggle_submissions_live.csv)
- `jnliang 0.526` 堆叠策略（Codex）：[casmi26-codex-stack-0526-frontier-strategy-20261206.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-stack-0526-frontier-strategy-20261206.md)
- Dec-6 公开区全景侦察：[casmi26-codex-dec6-public-recon-20261206.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-dec6-public-recon-20261206.md)
- 三轮可行性辩论终版蓝图：[casmi26-codex-debate-r3-final-blueprint-20261206.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-debate-r3-final-blueprint-20261206.md)
- `jnliang 0.526` 解码源码目录：`experiments/public-intel/jnliang_0526_deep_study/`
- `S17-v10 v5` 绿灯 Smoke 回执目录：`remote_outputs/s17_v10_v5_smoke/`

---

## 六、2026-12-07 Phase 0–6 孵化成果与 Codex 独立终审签字（追加持久化）

### 1. 候选孵化总账（全周期 `0` 次 `kaggle competitions submit`，严格 Zero-NIST & 离线 T4 复跑）
- **基础设施 `CV-v3`**：[eval_cv_v3.py](file:///root/autodl-tmp/enveda-casmi-2026/scripts/eval_cv_v3.py) 已完成构建与历史自检（永久废除 MaxEnt，覆盖 5 面板 4,120 分子：`cb=120`, `hard=500`, `hard_highpeak=269`, `tof2k=2000`, `np1500=1500`，Bemis–Murcko 骨架聚类 10,000 次配对自助法 `seed=20261206`）。
- **淘汰项 — Stage 3A 纯物理后置快筛（5 臂全杀）**：[stage3a_physics_screen.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/cv-v3/runs/stage3a_physics_screen.json)（4,120 分子）上 5 个独立后置物理臂（`magma_v2_plus_cal`, `magma_v2_plus_tfidf`, `phys_isotope_m1m2`, `phys_multi_adduct_ppm`, `phys_bpi_acidbase`）ΔMRR 仅 `-0.00011..+0.00012`，全部 `INCUBATION_PASS=False`，已干净淘汰不注入。
- **主候选 — `S19 v4`（`intoxicatinglips/casmi26-s19-s12b-long-h1p-v80`，Codex 终审 `APPROVED_FOR_USER_SUBMISSION_DECISION`，11/11 Pass）**：
  - **自研物理模型 `S19-H1P`**（[s19_h1p_model.py](file:///root/autodl-tmp/enveda-casmi-2026/src/s19_h1p_model.py)，`8,502,081` 参数，`33 MB` FP32，Zero-NIST 私有数据集 `intoxicatinglips/casmi26-s19-h1p`）：29-adduct（训练 99.815%、测试 100%）、`float64` `3.9 mDa` 高倍频傅里叶 + 6 基 Kendrick + 氮规则奇偶 + 23 直接 NL RBF、Evoformer `P×P` 精准质量差 2D 注意力偏置、`K=2` 多谱袋训练 + BPI/CE/极性质量门控、11 库 + `timsTOF` 对抗 GRL（`tims` BCE `0.031 → 0.33+`）、4,263-bit Multi-FP + 11 维分子式/RDBE 头；训练仅用官方 `input/train.parquet`（`269,090` 分子，0 NIST，严格隔离 `1,000` `Val1000` + 全部 `4,105` `CV-v3` 分子做三重盲测）；部署权重与 80,000 步审计权重完全同源（`sha256=31044d6f3650a7f68bfdaea75173f2243d4691467c321591678a4801ebe786bd`）。
  - **多维度紧致验证**（[eval_80k_full_cv3.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s19-h1p-v1/eval_80k_full_cv3.json) & [eval_80k_timstof_stress.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s19-h1p-v1/eval_80k_timstof_stress.json)）：
    - `Spearman(H1P, long) = 0.6173`（强正交）；`Val1000_All RealPop`: `S18a 0.82222 → S19 0.90258 (+0.08036 [0.06586, 0.09580], P=1.0000, W/L=182/28)`；零骨架重叠 `NovelScaf (N=367)`: `0.81827 → 0.91413 (+0.09586, P=1.0000, W/L=75/11)`。
    - **纯 Enveda `timsTOF` 压力测试（`N=646`, `223` 新骨架）**：`All_cap8` `+0.07703`（新骨架 `+0.11251`）；`LowSpec3 (2.94 specs 对齐 test 3.03)` `+0.08982`（新骨架 `+0.12441`, `W/L=53/3`）；`SingleSpec1 (质量门控退化为恒等)` `+0.10006`（新骨架 `+0.11278`, `W/L=70/9`）。
    - **三重盲测 `CV-v3`（4,120 未见分子，100% 覆盖）**：单模 `H1P` 在 `hard/HP/np1500` 直接反超完整 `S12b`；`KEEP1 alpha=0.75` 全过五闸（`hard +0.00402 5/5`, `HP +0.00165 4/5`, `tof2k +0.00158 4/5`, `np1500 +0.00758 5/5`, `cb +0.00256`, `0` R1 伤，外推 T4 `+0.75 min`）；Full-Rank 诊断净 Rank-1 收益 `57W/11L`。
  - **尺幅对齐补丁 + 6/6 单测 + Kaggle T4 Smoke v4 绿灯（`48.1 min`）**：捕获并修复 `S19-H1P` Multi-FP 导致的 `9×` `neural_fp` 方差漂移（防误触冻结 `parallax_physical.py:119` `-0.012` 阈值），零参数组内线性对齐 `_align_to_ref` 后 T4 实测 `primary_fp_std=0.00813`（对齐 `S18a 0.00850`）；仅改 Outer Cell 10（38/39 单元比特不变，`22/50` Zero-NIST 数据集）；[000-s19-h1p-receipt.json](file:///root/autodl-tmp/enveda-casmi-2026/remote_outputs/s19_v4_smoke/000-s19-h1p-receipt.json) & [000-wave7-receipt.json](file:///root/autodl-tmp/enveda-casmi-2026/remote_outputs/s19_v4_smoke/000-wave7-receipt.json) 全 `applied`，`rank1_changed=0`, `tail_changed=0`, `exact_candidate_set_preserved=true`, `submission_sha256=1fa7d6ce40d1356d85fae6a48a2acd1ee3d504403c9e11f35f19bfcc00890edb`。
- **备选候选 — `S18a v2`（`intoxicatinglips/casmi26-s18a-s12b-long-v80`，Codex 终审 `CONDITIONAL`，8 Pass / 3 Warn）**：
  - 纯单因素 `0.65*long + 0.35*v80`（仅改 Outer Cell 10，`21/50` 数据集，`Val1000 RealPop +0.07467, P=1.0000`），Kaggle T4 Smoke v2 `44.3 min` 全绿（`submission_sha256=c9f896c048fcf4fc6cb629f60d4a6cb451ae9bfc5f5e9be0f3f4a794f2dcf785`）；因 `long` 使用公开 `final_model.pt`（与本地审计 `best_validation_model.pt` 存在权重与 `CV-v3` 重叠不对称）降级为 `S19 v4` 之后的验证/备用候选。

### 2. Codex 终审裁决与解冻后执行顺序
- 完整终审报告：[casmi26-codex-final-signoff-s18a-s19-20261207.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-final-signoff-s18a-s19-20261207.md)
- **推荐顺序**：用户解除提交冻结后，**首选直接提交冻结版 `S19 v4`**；若额度充裕再补交 `S18a v2` 做单因素归因对照；若 `max(P19, P18) <= 0.526` 或 `P19 <= P18`，立即启动 `S20`。
- **残余诚实风险**：未在本地完整重放 `V66AG build_consensus + parallax_physical + ICE+GL` 全链；`S19-H1P` 为 98.14% 严格留出审计权重（非 100% refit）；`12` 分子 Commit Smoke 不等于 `400` 分子隐藏集统计；上游召回天花板仍受限于 `v1/FPNet` 候选池。

### 3. `S20+` 冲顶极限（联合脑暴 + Skills 深度挖掘路线图）
- 联合极限脑暴报告：[casmi26-codex-beyond-s19-limit-brainstorm-20261207.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-beyond-s19-limit-brainstorm-20261207.md)
- **七大已挖出高杠杆核弹（待下一波次执行）**：
  1. **S20-0 反事实召回诊断（30 分钟零风险）**：测清 `Recall@25` vs `Recall@45` vs 全库上限，定量锁定“候选池召回天花板”与 `parallax_physical.py:152` 锁死 Rank-25 的净损失。
  2. **双路神经召回扩容（`H1P` Multi-FP + `long` 反向召回 Top-100 → `S19` 重排）+ 打破 Rank-25 牢笼**：直击 `MRR ≈ P(进候选池) × MRR_cond` 的首要瓶颈。
  3. **`@cdeotte` 不确定性分流（`#612096`）+ 离线硬物理裂解引擎（`MetFrag 2.6.11` ~26s/120硬分子 / `SIRIUS 6.2.2` 核查协议后）**：仅对低边际 Top-25 触发纯物理键断裂评分。
  4. **Listwise Candidate-Set Transformer（Top-32 候选间自注意力，`eedi` 1st/5th + OOF 软分布蒸馏反哺双塔）**：原生解决同式位置异构体差集峰博弈。
  5. **`Seen vs Unseen` 先验漂移解耦校准（`eedi` 3rd `+0.036`）**：区分训练集见过与未见骨架动态缩放流行度权重，专攻私榜新骨架泛化。
  6. **Sub-center ArcFace (`k=2`) + 动态边际 + 窄 `2.0 mDa` NL RBF（区分 `SO3 79.9568` vs `HPO3 79.9663`）+ `@christofhenkel` 精确 Rank Matching (`#561510-04`)**。
  7. **终榜双槽低相关组合（`submission-portfolio.md`）**：Slot 1 稳健锚点（`S19 v4` 升级版） + Slot 2 激进上限（召回扩容 + Listwise + 离线物理）。

---

## 十二、2026-12-07 凌晨双轨突破与双发过夜实弹提交（`S20a v1` + `S21 v2 (2×S20-XPhys-Fwd384)`）

### 1. 公开区 `0.526` 深度解剖与误差台账
- 联合解剖报告：[casmi26-codex-public-0526-deep-anatomy-20261207.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-public-0526-deep-anatomy-20261207.md)；分层误差台账：[error_ledger_20261207.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s20/error_ledger_20261207.json)。
- 核心真相：`S12b (0.526)` Top-25 失误中 **89.7%–100.0% 均为同分子式结构异构体**（`cb 100%`, `hard 98.9%`, `np1500 94.6%`, `tof2k 89.7%`）；两大最大失血口为 **`neg_only`**（`hard 0.646` vs `dual 0.809`）与 **`MW>=450`**（`np1500 0.781` vs `0.897`）；公开 `0.526` 与 `S12b` 在 Cell 34 后完全正交，其强项来自生成式前向裂解（无诱饵捷径）+ 保槽位同式融合。

### 2. Track A：`S20a v1`（`intoxicatinglips/casmi26-s20a-s19-top12` v1）— **第 1 发实弹已提交（Ref `59456704`）**
- 相对 `S19 v4` 仅改 Cell 33（`ac.TOP_NEIGHBOURS: 8 → 12`，`MIN_SCORE=0.5`，其余 38/39 单元比特不变，22/50 Zero-NIST 数据集，离线 GPU）。
- Kaggle T4 Commit Smoke 全绿（`45.1 min`）：多召回 `+18` 个真实分子（`308` vs `290`，`17,805` 候选），仅增 `+1s`（`418s` vs `417s`），`rank1_changed=0`、`exact_candidate_set_preserved=true`，回执在 [remote_outputs/s20a_v1_smoke](file:///root/autodl-tmp/enveda-casmi-2026/remote_outputs/s20a_v1_smoke)。
- Codex 独立复核 `APPROVED_FOR_SUBMISSION_1`（[casmi26-codex-signoff-s20a-20261207.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-signoff-s20a-20261207.md)），已于 `2026-12-07 03:52 CST` 提交（Ref `59456704`, `PENDING`）。

### 3. Track B：`S20-XPhys-Fwd384`（双 `d=384, 26.5M` 20 通道全极性生成式前向物理模型）与 `S21 v2` — **第 2 发实弹已提交（Ref `59458787`）**
- **零泄漏 128 原子裂解缓存**（[audit.json](file:///root/autodl-tmp/enveda-casmi-2026/data/s20_xphys_cache/audit.json)）：`274,195` 全量官方 `train.parquet` 分子，0 失败，47.7M 裂解片段，20 通道 `(C,N,O,S,P,F,Cl)` 严格原子门控，`leakage=0`。
- **双强 `d=384` 专精 20 通道全极性前向权重**（Zero-NIST MIT 私有数据集 `intoxicatinglips/casmi26-s20-xphys` v2）：
  - `s20_xphys_fwd384_s2.pt`（18k 步，`20.9 min`，`VAL cos75=0.70235, ent=0.66743`，`sha256=dd2c3bec1de02ce91defe67a883668470043f093335283f02079f933c6a8f845`）
  - `s20_xphys_fwd384_s3.pt`（24k 步，`27.0 min`，`VAL cos75=0.70908, ent=0.67584`，`sha256=406ac7116ab17a6a5dce6ab6568335407f39eb39a698099406a882568a95f3a9`）
- **4,120 三盲未知分子零先验独立反超完整 `S12b (0.526)`**（[eval_cv3_2x384.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s20-xphys-fwd384-s3/eval_cv3_2x384.json)）：
  - `hard`: `S12b 0.77474 → 2×384 0.83565 (+0.06091)`；`hard_highpeak`: `0.77162 → 0.85649 (+0.08487)`；`tof2k`: `0.89661 → fwd384-s3 0.90241 (+0.00580)`；与 `S19-H1P` 正交性极强（`Spearman=0.44–0.45`）。
- **严格同构串行两阶段策略 `S21 v2`（`W065_z150_g06_m40_r10`）**（[audit_s21v2_aggressive_parity.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s20-xphys-fwd384-s3/audit_s21v2_aggressive_parity.json)）：
  - Ranks 2–25 同式保槽位融合（`w_s2=0.30, w_s3=0.35`, `b_rank=[-log1p(i)]` 尺度无关） + **`Class-1`（`library_max < 0.825`）保护下双强一致 Top-10 同式 Rank-1 跃迁**（`dz_s2 >= 1.50` 且 `dz_s3 >= 1.50` 且 `raw_gap >= 0.06` 且 `min_raw >= 0.40`，缺证据表时 fail-closed 自动退化为 `KEEP1=True`）。
  - 4,120 三盲分子实测（`S12b → S19_k1 → Cell 38`）：仅改 `1.36%`（`56/4120`）Rank-1，实现 **`+41/-5`（`8.2:1`）**；`cb` **`0/120` 零 Rank-1 伤害**（累计 `+0.00159`）；`hard +0.00657`（累计 `+0.00826`）；`hard_highpeak +0.00534`（`neg +0.00926`）；`tof2k +0.00457`（`5/5, P=1.00, R1 +18/-2, nov +0.00577, neg +0.00883`，累计 `+0.00575`）；`np1500 +0.00599`（`5/5, P=1.00, R1 +18/-2, nov +0.00783, mw>=450 +0.00875`，累计 `+0.00988`）。
- **Kaggle T4 Commit Smoke v4 全绿 + 本地/T4 逐字节 64 位 SHA-256 完全一致**：
  - `intoxicatinglips/casmi26-s21-s19-top12-xphys` v4 总耗时 `46.84 min`（Cell 38 双 384 模型仅 `7.76s` / 12 分子，外推 400 分子 `~1.93 min`），`r1_promote_active=true`、`n_class1_guarded=12`、`n_neg_scored=6`、`n_reranked=12`、`rank1_changed=0`；本地 RTX 4080 重放与远程 Kaggle T4 输出逐字节一致（`sha256=1c478e50996ae91165785d8deecc1835d5bfbfe1e0c5786232aed76a678dcd70`），回执在 [remote_outputs/s21_v4_smoke](file:///root/autodl-tmp/enveda-casmi-2026/remote_outputs/s21_v4_smoke)。
  - Codex 独立审计 `APPROVED_CONTINGENT_ON_T4_GREEN`（[casmi26-codex-audit-s21v2-20261207.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-audit-s21v2-20261207.md)）且全部 10/10 T4 强制闸门通过，已于 `2026-12-07 05:04 CST` 提交为 **第 2 发（`2/2`，Ref `59458787`, `PENDING`）**；授权额度已用尽（`0` 剩余），恢复严格提交冻结。

---

## 十三、2026-12-07 上午冲金全景蓝图（Claude × Codex 两轮 Max 推理持久化定案）

- 完整推演归档：第一轮 [casmi26-codex-gold-gap-roadmap-20261207.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-gold-gap-roadmap-20261207.md)、第二轮全景纠偏版 [casmi26-codex-gold-gap-round2-comprehensive-20261207.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-gold-gap-round2-comprehensive-20261207.md)。
- **实时榜单定位（`2026-12-07 10:35 CST`，`7,007` 队，Top 24 = 金牌，剩余 `7.9` 天）**：`#1–#2 = 0.575`，`#3–#12 = 0.550–0.561`，当前金牌线 `#24 = 0.540`（结赛预计 `0.548–0.555`），公开核天花板 `0.526–0.527`（`alexchilton` 230 发单旋钮全卡 `0.526`）。公榜仅 `~124` 题（1 个 Rank-1 翻转 `≈ ±0.008`），**私榜占 69%（`~276` 题）**。
- **6 条实证铁律（直接推翻第一轮盲区）**：
  1. **`enveda-180`（`1,153,785` 行 / `182,941` 唯一分子，占 train timsTOF 99.86%）是纯合成小分子反先验**；仅 **`enveda-np-examples`（`250` 唯一分子 / `1,184` 谱）** 是真实 Enveda 植物提取物 `timsTOF` 天然产物！不能均匀采样训练，也不能把 `enveda-180` 当新增 NP 谱库。
  2. **官方指标先做 RDKit 互变异构体归一化再比 `InChIKey14`**（约 8% 留出样本有异构体拷贝浪费槽位），必须严格对齐官方 RDKit 键去重与聚合。
  3. **98% 库内错误为同分子式结构异构体**；`timsTOF` 99% 质量误差在 `5 ppm` 内，死磕质量窗口收益 `≈ 0`。
  4. **`PubChem ∪ COCONUT` 之外的小库（ChEBI/LIPID MAPS/NPAtlas）零覆盖增量，且库成员硬标志在线上 LB 反掉分**；有效结构先验是**去立体化学、连续限权的植物天然产物似然 `NPX`**（实测线上 `+0.004`，且须与 `E180X/bio_prior` 去重校准）。
  5. **Class-3 假删库模拟虚高 3×**，不可作为立项依据；只认**真实缺库样本** + 高置信单跳提案正常竞争。
  6. **`test.parquet` 原始物理通道**：100% Bruker `timsTOF`、精确 7 种加合物、精确 8 档 CE（`20/40/60/stepped`）、`BPI` 0% 缺失；须区分采集策略与电离能力，保留跨 CE 能量存活轨迹（ER-MS）避免平均塌缩。
- **核心架构定案与 20 项杠杆优先级**：
  - **双体系路线**：**`A+`（升级锚点） + `Clean Pipeline B`（剥离 V66AG 公榜过拟合启发式的独立干净管线） → `A+B` 类别级校准融合**；终局双槽 = **Slot 1: `A+B`** + **Slot 2: `Clean Pipeline B`**（69% 私榜抗剧烈抖动保险丝，T4 目标 `2–4h` / 硬顶 `7.0h`）。
  - **核心必做（DO NOW）**：① 官方互变异构体键去重 + 7 轴 `CV-v4` 面板（以 `enveda-np-examples 250` 为主代理，禁止 Orbitrap 单独选型、禁止先知候选池）；② `PubChem ∪ COCONUT` 全量无先知 Top-100 召回扩容（`S19-H1P + DreaMS` 冻结近邻）；③ **硬同式负例 `Peak × Fragment` 2D 交叉注意力 Listwise 精排器**（核心王牌，预计 `+.007–.018`）；④ **`S22-XPhys-NP`**（NP 重要性加权 + 3 键糖苷/RDA + 多 CE 保留）；⑤ 去立体化学限权 `NPX`。
  - **门控测试（TEST-GATED）**：冻结 `DreaMS`（116M 编码器）探针、电离/加合物模型、ER-MS 曲线、高置信单跳提取物共现提案（`p > 0.80` 禁二跳）、全极性 `CFM-ID/ICEBERG`。
  - **明确砍掉（KILL）**：再拧 V66AG 单旋钮、再训同源 `Fwd384` 新种子、全量微调 `DreaMS`、从零训 De Novo、小库硬标志、严控 `<5 ppm` 质量窗、追逐公榜 124 题过拟合。
- **目标区间**：稳健目标 **`0.552–0.568`（稳金）**，冲刺 **`0.568–0.575`**。

---

## 十四、2026-12-07 中午实弹双发出分与双轨突破（`S21 v2 Δ_add = +0.007` 实证 + `0.527` 跨范式嫁接 + `S22-XPhys-NP-384`）

### 1. 今日 2/2 次实弹出分与铁律定论
- **Sub #1 (`59456704`, `S20a v1`)**：**`COMPLETE = 0.501`**（较 `S12b 0.526` 回退 `-0.025`，已永久回滚）。根因：Cell 10 删 `v1` + `S19-H1P` `neural_std` 漂移/全局否决 + 单线程 `TautomerEnumerator` 将隐藏集拖至 `7h13m` 触发超时护栏 + Cell 33 `timeout=900`。**绝对铁律：永不再改 V66AG 上游 Cell 10！**
- **Sub #2 (`59458787`, `S21 v2` = `S20a v1` + Cell 38 `2×S20-XPhys-Fwd384` + `C1-Guarded Unanimous R1`)**：**`COMPLETE = 0.508`** → **精确线上因果增量 `Δ_add = 0.508 - 0.501 = +0.007`！！**
  - 该单模块因果增幅（`+0.007`）超过 `alexchilton` 230 次提交 79 臂复盘中的全榜最大单臂涨幅（`+0.006`），100% 实证了我们的 **20 通道 128 原子 `2×S20-XPhys-Fwd384` + `C1-Guarded Unanimous R1`** 在隐藏测试集上是真金白银的强增量核弹——唯一失误是挂在了受损的 `S20a (0.501)` 上！

### 2. 公开区 `0.527` 源码审计与跨范式 10P 嫁接实测（[bench_cb_hard_summary.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/jnliang6p_vs_xphys/bench_cb_hard_summary.json)）
- **公开 `0.527` 完整解剖**：`dennis6886` / `kozykappa 0.527` / `ozertuu (12/7)` 三者数学 100% 等价 = 冻结 V66AG (`TOP_NEIGHBOURS=12, timeout=3600`) + Cell 35 `jnliang 6P`（`CC0` 且源码核实 100% Zero-NIST 纯生成/交叉注意力，`FUSE_KEEP1=True`, `STRICT sum_lam=1.00`）+ Cell 36–37 `STRAT`。
- **同台盲测结果（`cb 120` 含实测 `ICE+GL` + `hard 500`）**：
  - 我方 100% 盲测 `2×S20-XPhys-Fwd384` (`0.83565`) 在 `hard` 单模型反超 `jnliang` 全部 4 模型（`v9 0.83259`, `v10 0.81837`, `v11 0.72179`, `v7cp 0.69951`）；
  - 发现真·第三范式 **`DreamsFP-D2` (`ahmedberatozer/casmi26-dreamsfp-d2`, 公开 MIT/CC-BY-4.0 Zero-NIST, `~10s` T4)**（`hard 0.82676`, `rho=0.59–0.71`）+ 我方 **`DreamsNX 2-seed`**（`cb 0.76873`, `hard 0.78063`）；同时对照实验排雷 **`sid0sid/dreams_np_best.pt`（仅 `0.25–0.32`，淘汰）** 与 **`aryan_gnps_cc0`（98.2% 已在 `train.parquet` `pluskal_ms2` 内）**、确认 V66AG 已内置 RDKit 互变异构去重（`0.0%` 重复）。
  - 遵守 **`STRICT sum_lam = 1.00`** 干净嫁接进 `0.527` Cell 35（冻结 Cell 0–34 与 STRAT）：
    - `9P_k1` (`50% 6P + 25% 2×Fwd384 + 25% D2`)：`cb +0.00166`（`MW≥450 +0.02351`！），`hard +0.00042`；
    - `8P_guardR1_z12`：`cb +0.00161 (0W/0L)`，`hard +0.00446 (4W/0L = 100% 精度)`；
    - `10P_triR1`（三范式一致护栏 R1）：`cb +0.00162 (0W/0L)`，`hard +0.00212 (2W/0L = 100%)`；`10P_full_unlock`：`cb +0.00165`, `hard +0.00253 (neg +0.00513)`。

### 3. 全新杠杆 `S22-XPhys-NP-384`（修复 `S20` 域偏移 Bug + 封箱 `enveda-np-examples 250`）
- 抓出 `S20` 中 `has_tims *= 1.4` 误将合成库 `enveda-180` 提权至 ~75% 梯度的域偏移 Bug；[train_s22_xphys_np.py](file:///root/autodl-tmp/enveda-casmi-2026/scripts/train_s22_xphys_np.py) 彻底封箱隔离 **全部 `250` 个 `enveda-np-examples` + `4,105` 个 `CV-v3`**（`leakage=0`），将天然/多样谱占比拉升至 `87.7%`（负离子 `58.9%`、`MW≥450 38.8%`），双阶段联合训 `d=384` `S22-Fwd384-NP`（16k）+ 双向 `Peak↔Atom` 糖苷丢失定位 + Listwise Set-Attention `S22-IsoSet384-NP`（+12k，仅 2,000 步 `VAL@18000` 已达 **`iso_mrr_indep = 0.90853 / top1 = 85.33%`**！）。
- **明日（UTC Dec 8）提交主路线**：先在 `enveda-np-examples 231` 封箱集（`120/123` 同式异构体错误！）+ `CV-v3` 跑完 `S22` 与 `12P` 全评测，再将最强纯后置 **`kozykappa 0.527 + 2×S20-Fwd384 + S22-XPhys-NP + DreamsFP-D2 + DreamsNX` (`STRICT sum_lam=1.00`, 冻结 Cell 0–34)** 经 T4 绿灯 Smoke 后冲击 **`0.534–0.542+`**！

---

## 十五、2026-12-11 S40 候选定位与代码严谨度记录（追加持久化）

### 1. 候选共识
- **S40c 主攻**：`E1-541 + S39 G1+G6`。G6 是稀疏 Rank-1 救援器，只在 S38/S39 两个范式都显著领先原 Rank-1、且同时越过原 Top-5 与 MetFrag 门槛时尝试接管头部。
- **S40d 备选/防守**：`E1-541 + S39 G1-only`。严格保持原 Rank-1，只扩 Rank-2..25，部署语义更接近长期 `KEEP1` 铁律。
- 两者不是简单模型替换，而是补上两个正交缺口：S39 将候选召回从旧链路扩到约 `902k` BioNP/PubChemLite 池；E1 用多谱、碰撞能与加合物组内一致性做头部裁决。

### 2. 最新 runtime-faithful 证据
- S39-only P0（1,321 molecules / 6,107 spectra，Fold-0 checkpoints）：base `0.6227208540`；S40d `0.6445063133 (+0.0217854592)`；S40c `0.6490483269 (+0.0263274729)`；S40c−S40d `+0.0045420136 [+0.0018925057,+0.0076961898]`。S40c/S40d 均 `0/713` base-R1 losses。
- Joint runtime-cache mechanism replay：E1-only `0.6321833824 (+0.0094625284)`；S40d+E1 `0.6554828462 (+0.0327619922 [+0.0233152746,+0.0422271192])`，`61` new R1 / `32` lost；S40c+E1 `0.6600248598 (+0.0373040058 [+0.0269316689,+0.0477589300])`，`73` new R1 / `32` lost；S40c+E1−S40d+E1 `+0.0045420136 [+0.0018925057,+0.0076961898]`。
- 最新数字以 [p0_joint_e1_surrogate_report.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s40_candidates/p0_joint_e1_surrogate_report.json) 的 `results` 为准；`union_cache_results` 仅是“新 S39 候选也可获 E1 分数”的乐观敏感性诊断，不是部署路径。

### 3. 强点与边界
- 强点：S40c 直接覆盖“正确答案不在旧候选池”的召回失败，并通过跨范式双塔门槛限制头部翻转；400-molecule dry-run 中 G6 只触发 `18` 次、MetFrag veto `1` 次，说明其增益来自稀疏事件而非宽泛乱洗。
- 边界：实际 E1 缓存产生于 S39 之前，S39 新增候选没有现成 E1 分数；因此 S40c 的 G6 新头部绕过完整 E1 二次裁决。若以 fail-closed 为最高优先级，S40d 的语义更干净；若以本地点估计和隐藏集召回上限为目标，S40c 更有吸引力。
- Joint E1 只是 Fold-0 mechanism surrogate，不是公开 E1-541 `v1/v80` 的精确复现。Commit visible smoke 只覆盖 `12` 个 processed 分子，也不等价于 hidden rerun 的 `400` 分子全路径。

### 4. 当前发布门禁
- Bundle 文件完整性已通过：15 个数据文件逐个 SHA-256 与 manifest 一致，总计 `990,876,220` bytes；无软链接、无 `__pycache__`；Shot #1/#2 文件哈希未变。
- 但代码仍未达到部署放行：E1 rerun 顶层调用缺少 fail-closed wrapper；S38/S39 checkpoint 与 pool 缺少硬编码完整哈希门禁；G6 在 MetFrag 分数缺失时会 promotion 而非 abstain；joint replay cache 未绑定输入哈希；400-molecule notebook-faithful wrapper + E1 尚未端到端重放。
- 当前 manifest 状态仍为 `not_ready_pending_preflight_fixes`。Step 1 数据集上传已完成并进入 `ready`；在修复并复核前，不执行 Step 2 kernel push。
- 关键资产：[candidate_manifest.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s40_candidates/candidate_manifest.json)、[S40 improvement plan](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s40_candidates/improvement_plan.md)、[S40 experiment ledger](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s40_candidates/experiment_ledger.csv)、[S39 bundle](file:///root/autodl-tmp/enveda-casmi-2026/datasets/casmi26-s39-dual-whole-db-bundle)、[handoff](file:///root/autodl-tmp/enveda-casmi-2026/HANDOFF_TO_CDX_20261211.md)。
- 截至本记录，云侧 dataset create 为 `1`（S39 bundle `ready`），kernel push 为 `0`，正式 submit 为 `0`。

---

## 十六、2026-12-11 S39 / S40 模型目录持久化

- 完整模型介绍、权重 SHA、训练配方、推理门控、候选定位、指标口径和发布边界已归档到 [casmi26-s39-s40-model-catalog-20261211.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-s39-s40-model-catalog-20261211.md)。
- **S39 生产权重**：Full-v2 `s39_full_v2_h1024_s42.pt` 与 `s39_full_v2_h1280_s137.pt`，配合两个 Full S38 checkpoint 和官方 Zero-NIST DreaMS FP16 backbone。Fold-0/Fold-1 权重只用于 OOF、bridge 和 replay。
- **S39 推理族**：`901,859`-molecule BioNP+PubChemLite pool，systematic-offset ±15 ppm，canonical-IK14 union，S38/S39 50/50 z-score；G1 修改 R2..25，G6 为严格双范式 + Top-5 margin + MetFrag 的稀疏 R1 rescue。
- **S39 候选**：S39a = 纯 `0.531` 栈 + G1+G6；S39b = 同栈 + G1-only。二者保持 byte-identical，等待执行策略决定。
- **S40 候选**：S40c = `E1-541 + S39 G1+G6`，本地进攻主候选；S40d = `E1-541 + S39 G1-only`，KEEP1 防守 fallback。它们不是新神经权重，而是同一 S39 双路检索栈与 E1 的两种组合。
- 当前本地 runtime-faithful 指标：S40c+E1 `0.6600248598 (+0.0373040058)`；S40d+E1 `0.6554828462 (+0.0327619922)`；C−D `+0.0045420136 [+0.0018925057,+0.0076961898]`。E1-only `0.6321833824 (+0.0094625284)`。
- 当前模型目录状态为 `HOLD_PENDING_P0_P1_FIXES`，不是部署放行；S39 dataset 已上传并 `ready`，云侧 kernel push 仍为 `0`、submit 仍为 `0`。

---

## 十七、2026-12-11 E1-541 复现审计纠偏

- **`0.541` 标题声明被否决**：通过 Kaggle Search API 对精确 kernel `swx7ppj/casmi26-e1-multispectrum-adjudication-541` 复核，当前 live Public LB 为 **`0.456`**，不是 `0.541`；此前 `0.541` 只存在于标题。
- 本地确认 E1 的 `e1_frozen_spectra.parquet` 分数来源是公开 **v1 单模型**，不是 v1/v80 ensemble。visible molecule `m_005e53` 本地重算与作者 cache 的 mean abs error 为 `4.68e-7`，max abs error 为 `1.91e-6`，corr > `0.9999999999`。
- 精确作者的 visible Commit 输出只有 `12` 个 processed molecules；`e1_diag.json` 显示 `swaps=0`、`gate_passed=0`，其中 `9` 个 `no_valid_group`、`3` 个 `below_win_fraction`。因此 commit smoke 完全没有覆盖 hidden scoring 中 E1 的真实行为。
- 使用 v1 的共享 validation checkpoint（训练时排除同一批 27,383 random identities）在 P0 中 `269` 个有 OOF slate 的未见分子上重放真实 E1：
  - base MRR `0.6329796166`
  - after MRR `0.6348383526`
  - paired Δ `+0.0018587361`
  - 95% CI `[-0.0055762082,+0.0111524164]`
  - `15` swaps，`2` 个原 R1 丢失，`3` 个新 R1
  - 仅 `51` 个分子具备至少 2 个 condition group；该子集 Δ `+0.0098039216`，CI `[-0.0294117647,+0.0490196078]`
- 结论：E1 机制单独在 fold-safe OOF 上“弱正但不显著”，不足以支持 `0.541`；完整 E1-541 kernel 的 `0.456` 使其成为**不可信底座**。S40c/S40d 必须先脱离该底座或仅将 E1 作为受控 branch 重测，不能按当前组合 push。
- 审计工件：[report.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s40_candidates/e1_541_fold_safe/report.json)、[author e1_diag](file:///root/autodl-tmp/enveda-casmi-2026/experiments/public_intel_1209/e1_remote_outputs/cache/e1_diag.json)、[audit script](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s40_candidates/audit_e1_541_fold_safe.py)。

---

## 十八、2026-12-11 S41 trusted-0.531 新候选

- E1-541 base 已废弃，候选孵化重新回到可信的公开 `0.531` spine。
- **S41a**：`casmi26-s41a-0531-safe-g1only`，S39 whole-DB G1-only，字面 `KEEP1`。本地 P0 `0.6445063133`，相对 base `+0.0217854592 [+0.0165858844,+0.0274289002]`，`0/713` Rank-1 losses。
- **S41b**：`casmi26-s41b-0531-bionp-g6`，相同 G1 + **BioNP-only G6**。PubChemLite-only 可进 R2..25，但不能夺 Rank-1；MetFrag missing 时 abstain。本地 P0 `0.6491744939`，相对 base `+0.0264536399 [+0.0197405317,+0.0338728596]`，12 个新 Rank-1、`0/713` losses；相对 S41a `+0.0046681807 [+0.0020186727,+0.0078223568]`。
- 400-molecule full-checkpoint dry-run：S41a `58.6s`、S41b `56.6s`，峰值 VRAM `1.39 GB`；S41b 12 次 BioNP G6 触发、4 次 MetFrag veto、98 次 PubChemLite-only Rank-1 source reject、0 次 missing-MetFrag promotion。
- 所有 12 个模型/source/pool 文件在运行时逐项 SHA-256 校验；`lib_max>=0.80` byte-locked；S41a 输入 Rank-1 100% 保留；S41b 改动行数等于 G6 fired 数。
- 旧 S39a/S39b 两份 notebook 和 metadata 保持 byte-identical。S41 只新增两个 candidate。
- 推荐 **S41b 主攻，S41a 保底**。当前状态 `local_verified_pending_dataset_upload`；新的 private `intoxicatinglips/casmi26-s41-code-guard` 尚未上传，kernel push/submit 均为 `0`。
- 资产：[S41 plan](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s41_candidates/improvement_plan.md)、[manifest](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s41_candidates/candidate_manifest.json)、[verification](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s41_candidates/verification_report.json)、[plan tracker](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s41_candidates/plan_tracker.json)。

---

## 十九、2026-12-12 S52 条件式 Rank-1 Gate

- Gemini 28-lever 原文与一手来源审计已固化：
  - `documents/casmi26-gemini-28-levers-raw-20261212.txt`
  - `documents/casmi26-gemini-28-levers-audit-20261212.md`
- 五项预注册实验：
  - Full Rank-1 unlock：四 seed 平均 `+0.057809`，每个 seed `5/5` folds。
  - Margin gate（`score gap>0.5`、`lib_max<0.8`）：四 seed 平均
    `+0.058310`，每个 seed `5/5` folds，Rank-1 losses 仅 `13-15`。
  - Spectral-quality 特征：`-0.000261`，KILL。
  - Global Rank-1 uniqueness：`-0.001304`，KILL。
  - ECFP4 MMR：`-0.000138`，KILL。
- 阈值 `0.2-1.0` 在四 seed 上全部保持 `5/5` folds positive；`1.0` 是更低风险
  hedge，`0.5` 为当前主候选。
- 子群：class2 `+0.073243`、class3 `+0.054609`；class1 `-0.004873`。
- 新候选 **S52a**：
  - exact 0.532 + 原 S45c ranker + 条件式 Rank-1 gate；
  - 400 分子 dry-run PASS，`77` 次 gate fired，`lib_max>=0.80`
    byte-locked，Ranks 2-25 与 S45c byte-identical；
  - static/runtime audit PASS。
- 当前状态 `LOCAL_READY_PENDING_UPLOAD_APPROVAL`；S52 guard 未上传，
  kernel 未 push，submission 未提交。
- 资产：
  - `experiments/s52_candidates/S52_RANK1_GATE_REPORT.md`
  - `experiments/s52_candidates/s52a_candidate_manifest.json`
  - `experiments/s52_candidates/s52_experiment_cards.md`
  - `experiments/s52_candidates/s52_plan_judgment.txt`

---

## 二十、2026-12-12 exact-0.532 Public 作者名次与本地副本

- Live snapshot 中三份 exact-0.532 作者位置：
  - `cosmorin`：rank `554`，当前 public score `0.532`；
  - `banany338`：rank `643`，当前 public score `0.532`；
  - `mizeroluckygall`：rank `748`，当前 public score `0.532`。
- 按当前名次最高选择 `cosmorin/how-to-reach-silver-casmi26-0-532-reproduction`
  v1，并复制到：
  - `experiments/s53_candidates/exact0532_cosmorin_v1/source.ipynb`
- exact source SHA-256：
  `f0d15aa345f29e901a1c9909970bee2fb838f80e0ace8b44cd8f057bd552830a`
- 名次和成员快照：
  `experiments/s53_candidates/exact0532_cosmorin_v1/author_rank_snapshot.json`

---

## 二十一、2026-12-12 Gemini Round-2 下一步判断

- 原文与判断已固化：
  - `documents/casmi26-gemini-round2-advice-raw-20261212.txt`
  - `documents/casmi26-next-step-plan-20261212.md`
- 已快速证伪：
  - 旧 leader 固定 Rank 2：四 seed 全负，平均 `-0.002151`；
  - 简单跨模型族 veto：会同时阻断大量正确晋升；
  - official-key 去重：P0 中有重复槽位，但 official MRR 增量为 `0`。
- 远程对照：
  - `intoxicatinglips/casmi26-s52a-0-532-wholedb-rank1-gate` v3：RUNNING；
  - `intoxicatinglips/casmi26-cosmorin-0-532-exact-control` v1：RUNNING。
- 下一步先读 Commit 结果，再决定是否做 Head-only Specialist；
  不自动 Submit。
