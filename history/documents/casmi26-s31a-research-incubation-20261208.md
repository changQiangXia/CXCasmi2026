# CASMI 2026 `S30a` 提交归档与下一代更强候选 `S31a` 联合孵化报告（2026-12-08）

> **当前状态**：
> - **`S30a`**（`intoxicatinglips/casmi26-s30a-0531-b2subproc-d6-a1` v1）：线上 Kaggle T4 冒烟 52 分钟全绿，6 份回执全部通过，已消耗用户批准的 1 次额度正式提交（`Submission ref: 59538645`，等待 hidden scoring）。今日剩余额度 **`4 / 5`**，严格未动。
> - **`S31a`**（`intoxicatinglips/casmi26-s31a-0531-b2subproc-r2d2dnx-4xphys-ovf`）：已完成 3-世界零泄露实验、Codex (`cdx`) 两轮对抗审阅、全部工程修复打包与本地端到端 GPU + 数学一致性 + 护栏压测（100% PASS）。**按用户要求暂缓推送 Kaggle Notebook**，仅先上传私有模型数据集 `intoxicatinglips/casmi26-s22-xphys-np`。

---

## 1. Track 1 归档：`S30a` 线上冒烟与正式提交

| 项目 | 记录 |
|---|---|
| Kernel | `intoxicatinglips/casmi26-s30a-0531-b2subproc-d6-a1` (v1) |
| Kaggle T4 冒烟状态 | `KernelWorkerStatus.COMPLETE`（52 min，0 错误） |
| 核心工程修复验证 | `000-s30a-b2subproc-pc-audit.json`：`status="ok_2subproc"`, `torch_in_fork_proc=false`, `mp_method="spawn"`, `pre_fork_rss_mb=36.9`, `pre_fork_threads=1`, `d2_applied=true`, `n_blended=12`, `n_pc_nonempty=12/12`, `fallback_used=false` |
| 上游 DreamsNX 回执 | `000-wave10-pubchem-receipt.json`：`status="applied"`, `n_applied=12`, `n_changed_r1=3`, `n_rescued_from_ext=43`, `n_errors=0`, `secs=4.74`（与本地压测比特一致） |
| 下游 A1 / D6 回执 | `000-e160-s29-a1-receipt.json` (`n_linear_touch_ice_gl=0`)；`000-s28b-s20-g4-receipt.json` (`commit_dryrun_ok`, `n_models=2`, `n_mols_scored=12`, `would_fire_r1=1`, `6.47s`) |
| 正式提交记录 | `Submission ref: 59538645`（已记入 `data/submissions.jsonl`），今日剩余 **`4 / 5`** 次额度 |
| 线下归档目录 | `experiments/s30a_stress_test/kaggle_smoke_receipts/` |

---

## 2. Track 2 研究突破：抓出泄露陷阱、训练 3-世界零泄露 `S22-NP384-s2`、科学淘汰 `2xS31`

### 2.1 关键止损：捕获 `S20` 数据泄露并重新训练严格零泄露 `S22-NP384-s2`
- 核查 `data/s19_h1p_cache/molecules.parquet` 时发现：`S20-XPhys-Fwd384`（`s2/s3`）在 World 1（`blind_holdout` 4,105）完全零泄露，但在 `np246`（`224/246` 在训练集中）与 `CV5.0`（`1,049/1,139` 在训练集中）存在严重重叠。
- 立即禁止在 `np246` 与 `CV5.0` 上使用 `S20` 评估，并编写 `scripts/train_s22_xphys_np_3way0leak.py`，在训练集中严格剔除全部 `blind_holdout`（4,105）+ `enp250`（250）+ `CV5.0` 的全部精确 `ik14` 与 Murcko 骨架分子（共 27,201 个分子，3-世界交集严格断言为 `0`）。
- 在本地 RTX 4080 上纯 Phase-1 前向碎裂物理训练 24,000 步（余弦退火，27.12 min，`np_share=0.795`, `neg_share=0.590`, `mw450_share=0.354`, `e180_w=0.40`），单调提升至 **`VAL@24000: fwd_cos75=0.71570, fwd_ent=0.67886, best_fwd=0.69912`**（大幅超越 `s1` 的 `0.66273`，`+0.0364`）。
- 权重校验：
  - `s22_xphys_np384_s1.pt`：`c5780fbd4e71e6e5aa13d683b47bb21eb7875d824fe8baf4762e04b4a467e0f7`
  - `s22_xphys_np384_s2.pt`：`2f411e17bef554e7d366c13917d407c9c6276b6977972b363d3958fa740b3a81`

### 2.2 三世界 100% 零泄露核心证据（`experiments/s31_research_1208/master_3world_0leak_report.json`）

#### World 3：`CV5.0`（`n = 1,097`，3-世界零分子 & 零 Murcko 骨架泄露）
- `S22-NP384-s2` 单模型：真实 `MRR25 = 0.80004` vs 随机置乱谱图 `0.20869`（信号差 `+0.59136`）。
- 5-折 Murcko OOF 融合（`raw_z`）：
  | 配置 | MRR25 | 同分子式 MRR | vs `Mono` | 95% 骨架 Bootstrap CI | `minF` | 极性 (`pos / dual / neg`) | 置乱零假设 |
  |---|---:|---:|---:|---|---:|---|---:|
  | `Mono (FPNet+D2+DNX)` | `0.64966` | `0.81919` | `0.00000` | — | `0.00000` | — | `0.00000` |
  | `Mono + 2xS31` | `0.66748` | `0.83946` | `+0.01782` | `[+0.00987, +0.02604], p=1.000` | `+0.01158` | `+0.0198 / +0.0172 / +0.0077` | `-0.01461` |
  | **`Mono + S22-NP384-s2`** | **`0.68502`** | **`0.86449`** | **`+0.03536`** | **`[+0.02671, +0.04442], p=1.000`** | **`+0.02775`** | **`+0.0239 / +0.0433 / +0.0616`** | **`-0.04729`** |
  | `Mono + 2xS31 + S22-s2` | `0.68382` | `0.86268` | `+0.03416` | `[+0.02518, +0.04349], p=1.000` | `+0.02610` | `+0.0261 / +0.0406 / +0.0453` | `-0.05096` |
- **边际检验（科学淘汰 `2xS31`）**：在 `S22-s2` 基础上再加 `2xS31`，`raw_z` 为 **`-0.00120`**（`p = 0.3020`），`probit` 为 **`-0.00067`**（`p = 0.3724`），且在 World 1 触发 `cb VETO FAIL`、无 timsTOF 证据（`n_tims=0`）。因此按 Codex 强制要求**彻底淘汰 `2xS31`（0 挂载、0 推理代码、回执断言 `n_s31_models == 0`）**。

#### World 1：`cb / hard / np1500 / tof2k`（`4P + 2xS20 + 2xS22-NP384` 100% 零泄露）
| 方案 | `d_cb` | `d_hard` | `d_np1500` | `d_tof2k` | `P1_Central` | `P2_HardPrivate` | `dP1 vs S30a` | `dP2 vs S30a` | `cb VETO` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `S30a: A1 + D6(2xS20)` | `+0.00417` | `+0.00457` | `+0.00103` | `+0.02879` | `+0.00622` | `+0.00852` | `0.00000` | `0.00000` | **PASS** |
| `A1 + D6(4xXPhys_MeanZ)` | `+0.00417` | `+0.00457` | `+0.00103` | `+0.02812` | `+0.00615` | `+0.00839` | `-0.00007` | `-0.00013` | **PASS** |
| **`S31a: A1 + D6(4xX_MeanZ) + 4PX_Ovf(mean .8,.8)`** | **`+0.00417`** | **`+0.00457`** | **`+0.00153`** | **`+0.04180`** | **`+0.00759`** | **`+0.01123`** | **`+0.00138`** | **`+0.00270`** | **PASS** |

- `4PX_Ovf` 在 `cb` 上为 `0W / 0L`（完全不碰高风险分子），在 `tof2k` 上取得 **`51W / 5L`（91.1% 胜率）**。

#### World 2：`np246` 三种上游候选池（100% 零泄露：禁用 `S20`，仅用 `2xS22-NP384` + 零成本 `D2+DNX`）
| 上游候选池 | `0531_std` | `0531_A1` | `Ref: A1+D6(2xS22)` | `+ R2(D2+DNX 0.30)` | `NULL(Shuf DNX)` | **`S31a: +R2(0.30)+D6+4PX_Ovf(m.8,.8)`** | vs `Ref`（CI95, `p`） | `MW>=450` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `np246_base_fp25` | `0.43224` | `0.44305` | `0.45578` | `0.46556` (`+0.00977`) | `0.44955` (`-0.00624`) | **`0.47941`** | **`+0.02363`** (`[+0.0086, +0.0398], p=0.999`) | **`+0.0421`** |
| `np246_d2` | `0.44541` | `0.45516` | `0.47016` | `0.48133` (`+0.01117`) | `0.46284` (`-0.00732`) | **`0.49461`** | **`+0.02446`** (`[+0.0118, +0.0387], p=1.000`) | **`+0.0166`** |
| `np246_d2_05dnx` | `0.44943` | `0.46001` | `0.47928` | `0.48794` (`+0.00867`) | `0.46962` (`-0.00966`) | **`0.49866`** | **`+0.01938`** (`[+0.0079, +0.0330], p=1.000`) | **`+0.0213`** |

- 三个极性（`pos_only`, `dual`, `neg_only`）与大分子段（`MW >= 450`）在全部 3 个上游池中**全部同时为正**；置乱 `DNX` 零假设在全部 3 个池中均为显著负值（`-0.0062` 到 `-0.0097`），证实机制真实有效而非随机噪声。
- 相对 `0531_base`（`0.43224`），`S31a` 全链路累计达到 **`0.49866`（`+0.06642` / `+6.64` 分）**。

> **口径说明（采纳 Codex Round-2 审慎界定）**：
> 1. `4xXPhys (2xS20 + 2xS22)` 定性为**跨分布家族多样化集成**（保留 `S30a` 在 Orbitrap 上已验证的 `2xS20` 家族，同时叠加更强且严格三世界零泄露的 `2xS22-NP384` 家族），而非声称在所有尺子上严格压倒 `2xS22`。
> 2. Stage A (`D6`) 维持与 `S28b/S30a` 完全一致的 `lib < 0.825` 护栏（保留 `cb` 上唯一 1W/0L `+0.00417` `VETO=PASS`）；Stage B (`4PX_Ovf`) 与 `Outer[37]` `R2(D2+DNX)` 则严格执行 `ICE/GL forbidden`（`n_4px_touch_ice_gl == 0`, `n_d2dnx_touch_ice_gl == 0`, `n_linear_touch_ice_gl == 0`）。

---

## 3. `S31a` 工程架构与 Codex Round-2 全部必改项落地

打包脚本：`scripts/stage_s31a_0531_b2subproc_r2d2dnx_4xphys_ovf.py`
产物目录：`notebooks/submission/candidate-s31a-0531-b2subproc-r2d2dnx-4xphys-ovf/`
产物 SHA-256：`bf1e094714521e6197fa7078a17d65f65749ea507afecb3d4215f525bc28eeaa`（44 外层 Cell，59 冻结 Cell，27 私有/公开数据集，0 S31 挂载，仅改 Outer `[7, 37, 42]` 与 Frozen `[34, 40]`，其余字节级不动）。

1. **`Frozen[34]`（2-Subproc 隔离 + `pc_d2_logits.npz`）**：
   - `pc_runner_cpu.py` 与线上全绿 `S30a` 字节级一致（`torch` 禁入、`spawn Pool(4)`、`~30 MB` RSS、1 线程）。
   - `pc_logits_gpu.py` 新增原子落盘 `allow_pickle=False` 的版本化缓存 `pc_d2_logits.npz`（`schema_version="s31a_d2_logits_v1"`, `molecule_ids`, `z_d2` float32, `d2_model_sha256`, `fp_bits_sha256`），与 `pc_d2_emb.npz` 1:1 严格对齐后立即退出 GPU 子进程。
2. **`Outer[37]`（`A1` + 零成本 `R2(D2+DNX, w=0.30)`）**：
   - 严格校验 `schema_version`、`d2_model_sha256`、`fp_bits_sha256` 及 `pc_d2_emb.npz` 分子 ID 1:1 对齐，不匹配直接报错拒绝消费。
   - 落实 Codex 覆盖与方差护栏：`common = top25 ∩ d2 ∩ dnx` 去重后 `len(common) >= 5` 且两模型均有限且标准差 > `1e-9`，绝不将缺失候选填 `0`；严格 `PinR1` 且仅在非 ICE/非 GL 且 `lib < 0.825` 生效。
3. **`Outer[42]`（`4xXPhys D6_MeanZ + 4PX_Ovf`）**：
   - 加载并校验 4 个前向物理权重 SHA-256（`2xS20 + 2xS22-NP384`），断言 `n_s31_models == 0`。
   - 单次共享 RDKit 图解析 + 逐分子 `K <= 25` 微批前向推理（峰值显存仅 `0.518 GB`）。
   - 落实 Codex **粘性阶段追踪器**：`c2_touched` 直接从 `c2a_real_audit.json` 与 `submission_pre_c2probe.csv` 差分读取，`d6_touched` 粘性标记，绝不依赖陈旧的 `_top25_by_mid` 快照；Stage B (`4PX_Ovf`, `x_mode="mean"`) 仅对未触碰且 ICE-blind 且 `lib < 0.825` 生效。

---

## 4. 本地端到端 GPU + 数学一致性 + 护栏压测结果（100% PASS）

测试脚本：`scripts/stress_test_s31a_e2e.py`（直接从已打包 `.ipynb` 抽取真实代码运行）
完整报告：`experiments/s31a_stress_test/s31a_e2e_report.json`（耗时 `98.6s`）

| 测试项 | 实测结果 | 状态 |
|---|---|---|
| 结构与元数据断言 | 44 外层 / 59 冻结 / 27 数据集 / `0` S31 / 仅 `[7, 37, 42]` 与 `[34, 40]` 变更 | **PASS** |
| `Test 1`: `Frozen[34]` GPU (`FP16, bs=32`) | `8.98s`，`pc_d2_logits.npz` `allow_pickle=False` 通过，`shape=(12, 10226)`，与 `emb` 1:1 对齐 | **PASS** |
| `Test 1`: `Frozen[34]` CPU `spawn(4)` + `Frozen[40]` DNX | `52.16s`，`RSS=29.5 MB`，`threads=1`，`torch=False`，`12/12` PC；DNX `12/12` (`n_changed_r1=3`, `4.33s`) | **PASS** |
| `Test 1`: 缺失 D2 故障注入 | 干净回退原版 `z_prod`，`0` 残留缓存文件 | **PASS** |
| `Test 2`: `Outer[37]` `R2(D2+DNX)` 实跑与数学一致性 | `1.56s`，`12/12` 评分，`0` NaN，`max_z_diff = 0.00e+00`，`gl_fuse.rerank_multi` 排序 `12/12` 完全一致 | **PASS** |
| `Test 2`: 覆盖 `<5` 与 4 类损坏缓存护栏 | `common<5` 跳过零填补；错误 schema / D2 SHA / fp_bits SHA / emb 错位全部触发 `ValueError` | **PASS** |
| `Test 3A`: `Outer[42]` 4 模型烟测实跑 | `12/12` × 4 模型，`0` NaN，`n_s31_models=0`，**峰值显存 `0.518 GB`**，`score=2.34s`（2,000 分子 RTX4080 预计 ~6.5 min，T4 预计 ~15–20 min） | **PASS** |
| `Test 3B`: `IS_RERUN=True` 护栏全覆盖 | 粘性 `c2_touched`（audit + pre_c2 diff）、ICE 拦截、`lib>=0.825` 拦截、`D6` 与 `4PX_Ovf` 原子改写全通 | **PASS** |
| `Test 3C`: 基准比特级一致率 | `cb` **`120 / 120`**（`d6=1, ovf=0`）、`np246_d2_05dnx` **`246 / 246`**（`d6=26, ovf=23`），`diffs=0` | **PASS** |
| 冻结尺子完整性 | `cv42_manifest.json` (`7e2c71d1...`) 与 `cv50_top25_slates.parquet` (`1ed49096...`) SHA-256 完好 | **PASS** |

---

## 5. 私有数据集上传与后续待用户指令事项

- **私有数据集 `intoxicatinglips/casmi26-s22-xphys-np`**（状态：`ready`，私有）：
  - 远端文件字节核对 100% 一致：`s22_xphys_np384_s1.pt`（`106,172,072 B`）、`s22_xphys_np384_s2.pt`（`106,172,008 B`）、`SHA256SUMS.txt`（`176 B`）。
  - 针对 `kaggle` CLI 默认 HTTP/1.1 单 PUT 触发 502/超时问题，采用官方 `KaggleApi.dataset_create_new` + `curl` HTTP/2 8 MiB GCS 分块断点续传（`scripts/upload_s22_dataset_chunked.py`）顺利传完。
- **暂缓事项（按用户指令严格等待）**：
  - 暂不推送 `S31a` Notebook 到 Kaggle；
  - 暂不消耗剩余 `4 / 5` 次每日提交额度；
  - 待用户确认时机（如等待 `S30a` 线上得分或直接推送 `S31a` 冒烟）后再执行推送与回执审计。

---

## 6. 线上 Kaggle T4 冒烟回执审计（2026-12-08 20:33 CST — 100% GREEN，未提交）

- **Kernel**：`intoxicatinglips/casmi26-s31a-0531-b2sub-r2d2dnx-4xxphys-ovf` **v2**（`KernelWorkerStatus.COMPLETE`，耗时约 53 min）
- **回执归档目录**：`experiments/s31a_stress_test/kaggle_smoke_receipts/`（全部 8 份回执已拉回核验）
- **全部 Codex Round-2 线上门禁 100% PASS**：
  - `000-s31a-b2subproc-pc-audit.json`：`status="ok_2subproc"`, `torch_in_fork_proc=false`, `mp_method="spawn"`, `pre_fork_rss_mb=36.9`, `pre_fork_threads=1`, `gpu_secs=20.77`, `cpu_fork_secs=94.98`, `n_pc_nonempty=12/12`, `d2_logits_allow_pickle_false_ok=true`, `d2_logits_schema="s31a_d2_logits_v1"`, `d2_logits_n_mols=12`, `d2_logits_finite=true`, `fallback_used=false`。
  - `000-wave10-pubchem-receipt.json`：`status="applied"`, `n_applied=12`, `n_changed_r1=3`, `n_rescued_from_ext=43`, `n_errors=0`, `secs=4.51`。
  - `000-e160-s31a-d2dnx-receipt.json`：`status="applied"`, `cache_sha_ok=true`, `emb_align_ok=true`, `n_d2_scored=12`, `n_dnx_scored=12`, `n_combined_valid=12`, `n_nan_scores=0`, `n_unscored_current_cands=0`, `n_d2dnx_touch_ice_gl=0`, `n_linear_touch_ice_gl=0`, `n_pinr1_violations=0`, `secs=1.95`。
  - `000-s31a-4xphys-d6-ovf-receipt.json`：`status="commit_dryrun_ok"`, `n_models=4`, `n_s31_models=0`, `n_mols_scored=12`, 四模型均 `12/12`, `n_nan_scores=0`, `n_unscored_current_cands=0`, `n_4px_touch_ice_gl=0`, `n_order_mismatch=0`, `n_dup_cands=0`, 4 份权重 SHA-256 全精确匹配，`parse_s=0.9s`, `score_s=5.47s`（2,000 隐藏分子 T4 预计仅 ~15 min！）, `would_fire_d6=1`, `rank1_changed=0`。
  - `000-v66ag-proof.json`：`rows=400`, `analog_rows=308`, `sha256="02d821754b4abfb69f2820c898d1e36b9f87fea8c13a4c6310beb74295ad050e"`（与 `S30a` 比特级一致）。
- **提交额度状态**：**严格未提交**，今日 `4 / 5` 额度完好，随时可按用户指令一键提交 `S31a` v2。
