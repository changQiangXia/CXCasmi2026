# CASMI 2026 交接文档（Handoff to Codex / cdx）
**交接时间**：2026-12-11 21:15 CST  
**工作目录**：`/root/autodl-tmp/enveda-casmi-2026`  
**比赛**：`enveda-CASMI26-molecule-id-mass-spectra`（截止 `2026-12-14 23:59 UTC`）  
**当前线上最高基线**：`0.531`（`sanpier 0.531`）

---

## 1. 硬约束与红线（务必严格遵守）
1. **线上 Kaggle GPU 配额仅剩约 2 发**：采用 `2-Shot Strategy A` —— **先只推 Shot #1 (`G1 + 保守 G6`)**，等 Commit 成功 + 正式 Submit 出分后，再根据 Public LB 分数决定是否打 Shot #2（`G1-only` 硬底线/对照，或针对性微调）。**切勿未经用户确认连续把两发一起推掉。**
2. **严格零 NIST 合规**：只使用官方 Zenodo `10997887` `ssl_model.ckpt`（`sha256=4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef`，已打包为混合 FP16 `dreams_backbone_fp16.pt` 并内置 SHA-256 断言）。严禁使用任何 NIST 权重或无公开训练代码的第三方 `.pt`。
3. **环境路径**：
   - ML/PyTorch/RDKit Python：`/root/autodl-tmp/enveda-casmi-2026/.mamba-repro312/bin/python`（RDKit `2026.03.3`，与 Kaggle 线上 `metric/rdkit-2026-3-3-wheel` 完全一致）
   - Kaggle CLI：`/root/autodl-tmp/enveda-casmi-2026/.mamba-kaggle/bin/kaggle`
   - 若遇到 `curl: (28) Proxy CONNECT aborted`（`/root/.curlrc` 旧代理），curl 下载务必加 `--noproxy '*'`。
4. **本地硬件**：RTX 4080 32GB 空闲，磁盘剩余 ~34 GB。

---

## 2. 已完成并验证的就绪资产（S39 数据集已上传/ready；kernel 未推送）

### A. 私有 Kaggle 数据集包（已上传并 `ready`，16 本地文件，990.9 MB，零 `__pycache__`）
- 路径：`datasets/casmi26-s39-dual-whole-db-bundle/`
- Slug：`intoxicatinglips/casmi26-s39-dual-whole-db-bundle`（`dataset-metadata.json` 已写好）
- 状态：`ready`；远端 15 个 artifact、`990,879,453` bytes；回执 `experiments/s39_dreams/upload_receipt.json`
- 校验：远端文件名/大小 15/15 匹配；`manifest.json`、`pool_manifest.json`、核心 overlay 源码 SHA-256 抽查匹配
- 内容：
  - `models/s38_w384l6_full_np4.pt` + `models/s38_w512l8_full_np4.pt`（2-seed 全量 `S38-SpecBiEnc-NP4`）
  - `models/dreams_backbone_fp16.pt`（206.1 MB，零 NIST，实测 `FP16 vs FP32 min_cos = 1.000000`）
  - `models/s39_full_v2_h1024_s42.pt` + `models/s39_full_v2_h1280_s137.pt`（2-seed 全量 `S39-DreaMS-NP4`，`eff_rank=[23.4, 23.5]`，383 个 `test.parquet ±15ppm` 窗口 bridge Spearman=`0.8911`）
  - `pool_911k/pool_meta.parquet` + `pool_multifp3238_packed.npy`（`901,859` BioNP+PubChemLite 小分子 `40–1600 Da`，剔除 `182,937` E180X Tier-A，`365.25 MB`，切片 `[1024:3072]` 即 `Morgan-2048`，通过 `10,000/10,000` 位级一致性检查）
  - `src/`：全部独立推理代码（`s39_dual_whole_db_postproc.py`、`frag_rescore.py`、`s39_dreams_backbone.py`、`ref_dreams_backbone_mit.py`、`s38_specbienc_*.py`）
  - `manifest.json`：全文件 SHA-256 与验证报告

### B. 两份就绪的 Kaggle 提交 Notebook（基于纯 `sanpier 0.531` 第 42 格前插入单格 fail-closed 覆盖）
1. **Shot #1（主推，`G1 + 保守 G6`）**：
   - 目录：`notebooks/submission/casmi26-s39a-dual-wholedb-g1g6/`
   - Slug：`intoxicatinglips/casmi26-s39a-dual-wholedb-g1g6`
   - 核心配置：`902k BioNP+PCL ±15 ppm`，`Hybrid Z-RRF`，`mg_g1=0.25`，`MetFrag-lite MFw=0.20`，`sym_bp=0.00`，`lib_max<0.80` 锁；`G6` 需同时满足 `d38_r1>1.2 & d39_r1>1.2 & d38_top5>0.2 & d39_top5>0.2` + `MetFrag veto >= -0.05`。
2. **Shot #2（备用对照/硬底线，`G1-only`）**：
   - 目录：`notebooks/submission/casmi26-s39b-dual-wholedb-g1only/`
   - Slug：`intoxicatinglips/casmi26-s39b-dual-wholedb-g1only`
   - 与 Shot #1 仅相差 `S39_ENABLE_G6 = False`（100% `KEEP1`，0 Rank-1 改动）。

### C. 核心验证证据（供随时查证）
- Fold-0 零泄漏 P0 验证（1,321 分子，多谱均值 4.62 谱/分子）：
  - `Shot #2 (G1_ONLY)`：`BioNP Δ = +0.02381 [+0.0181, +0.0296]`，`imp/dem = 120/31`，`R1_lost = 0/713`
  - `Shot #1 (G1+G6 mg=1.2)`：`BioNP Δ = +0.02994 [+0.0224, +0.0379]`，`R1_changed = 27/1321`，`R1_lost = 0/713`
  - `Shot #1 - Shot #2` 配对差值：`+0.00613 [+0.00292, +0.01008]`，`imp/dem = 13/1`
- 独立 Fold-1 零重叠 OOF 验证（`n=1,146` 未见分子）：正交性 `ρ=0.6447`，`DUAL` 全分层超越单塔（`NP R@1 +4.4%`, `NEG R@25=96.9%`），`MFw=0.20` 净增 `+0.00777`。
- 400 分子隐藏集规模端到端 Dry-Run（`experiments/s39_dreams/final_bundle_verification_report.json`）：
  - 全程 **`51.1s`**，峰值显存 **`1.55 GB`**（Kaggle T4 预计额外耗时 ~3.5 分钟），全部不变量 100% 通过。
- `cdx(max)` 审查记录：`experiments/s39_dreams/cdx_f0_f1_gate_review_reply.md`。

---

## 3. 接手后的标准操作流（SOP）

### Step 1：上传私有数据集（已完成，2026-12-11）
当前状态为 `ready`。若后续 bundle 内容变化，使用 `kaggle datasets version`，不要重复 create。
```bash
cd /root/autodl-tmp/enveda-casmi-2026
# 若数据集尚未创建，用 create；若已存在则用 version
.mamba-kaggle/bin/kaggle datasets create -p datasets/casmi26-s39-dual-whole-db-bundle --dir-mode zip
# 等待 Kaggle 后台处理完成（确认状态 ready）
.mamba-kaggle/bin/kaggle datasets status intoxicatinglips/casmi26-s39-dual-whole-db-bundle
```
*(注意：上传前确保 `datasets/casmi26-s39-dual-whole-db-bundle/src/__pycache__` 不存在。)*

### Step 2：推送 Shot #1 Commit（只推 Shot #1，不动 Shot #2！）
```bash
cd /root/autodl-tmp/enveda-casmi-2026
.mamba-kaggle/bin/kaggle kernels push -p notebooks/submission/casmi26-s39a-dual-wholedb-g1g6
```
查看运行状态：
```bash
.mamba-kaggle/bin/kaggle kernels status intoxicatinglips/casmi26-s39a-dual-wholedb-g1g6
```
*(经验提醒：如果 Kernel 卡在 `queued` 或启动异常长时间卡死，提醒用户检查 Kaggle 网页端是否需要取消重推。Commit 正常只需几分钟，因为只跑 3 个公开测试分子。)*

### Step 3：精准检查 Commit 审计日志（勿整包下载大缓存！）
Commit 状态变为 `complete` 后，只看 `s39_overlay_audit.json` 与 `000-v66ag-proof.json`：
```bash
# 查看输出文件列表
.mamba-kaggle/bin/kaggle kernels output intoxicatinglips/casmi26-s39a-dual-wholedb-g1g6 -p /tmp/s39a_out --force
# 若输出包含大文件，改用 API 精准拉取 s39_overlay_audit.json 和 .log
cat /tmp/s39a_out/s39_overlay_audit.json
cat /tmp/s39a_out/000-v66ag-proof.json
```
核对要点：
- `bit_verify_n == 1000` 且无异常；
- `timed_out == False`；
- `000-v66ag-proof.json` 正常生成；
- `submission.csv` 正常写入且非空。

### Step 4：正式提交打分（Scoring Rerun）
确认 Commit dry-run 100% 干净且经用户同意后，用 Kaggle 网页端或 API 将 Shot #1 的 Commit 版本提交到比赛打分（约 5–6.5 小时出分）。

### Step 5：根据 Shot #1 出分决策 Shot #2（最后 1 发 GPU）
- **若 Shot #1 明显突破 `0.531`（例如 `>= 0.540`）**：仍可根据差距决定是否用 Shot #2 跑 `casmi26-s39b-dual-wholedb-g1only` 验证 `G6` 净贡献（两者差值噪声仅 `σ_Δ ≈ 0.0016`），或在 `G1+G6` 基础上微调。
- **若 Shot #1 不达预期或低于预期**：立刻检查是否 `G6` 触发过激（对比 `G1-only`），直接推送 Shot #2 `notebooks/submission/casmi26-s39b-dual-wholedb-g1only` 锁定零 R1 风险的 `G1` 收益。
- **额外提示（配额备选）**：如 `cdx(max)` 指出，Kaggle CPU 与 GPU 配额分开计算，若想多测一发纯后处理可评估是否能在 9h CPU 跑通（但 `sanpier` 上游本身依赖 T4 GPU，故主线仍按 2 发 GPU 精打细算）。
