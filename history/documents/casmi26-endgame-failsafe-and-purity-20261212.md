# CASMI26 收官前 Fail-Safe、折间纯净度与提交收敛

日期：2026-12-12  
状态：本地验证完成；未上传新数据集、未推送新 Kernel、未提交竞赛。

## 1. 本轮结论

### 1.0 两个 commit 的实际终态

- `casmi26-cosmorin-0-532-exact-control`：`KernelWorkerStatus.COMPLETE`
- `casmi26-s52a-0-532-wholedb-rank1-gate`：`KernelWorkerStatus.ERROR`

S52a 的失败发生在 base pipeline，不是 S52a overlay：

1. `find('pool_meta.parquet')` 按路径长度优先选中了
   `casmi26-s39-dual-whole-db-bundle/pool_911k/pool_meta.parquet`
2. 该 pool 没有 base PubChem 所需的 `fp_bits.npy`
3. PubChem channel 退出后，Engine-1 找不到 `work/train_structs.parquet`
4. `Public 0.465 pipeline failed with exit code 1`

S39 bundle 给 overlay 使用的 packed MultiFP-3238 布局与 base pipeline
所需的 v2 10,226-bit pool 不同。control 没带 S39 bundle，因此路径没有
被遮蔽并成功完成。

修复已放入 S52b 本地包：在一层运行时 guard 中把
`pool_meta.parquet` 的路径解析强制优先到 `casmi26-v2-pool`，不改
base frozen notebook 的字节。单元测试和 20 分子 overlay smoke 均通过。

### 1.1 静默回退：已定位，已做本地单分子级修复

原 S52a overlay 的顶层 `except` 会在 hidden rerun 出错时保留整张上游
`submission.csv`，且不写审计。Kaggle hidden scoring 的 `/kaggle/working`
输出不可见，因此不能依赖 Commit 阶段 audit 证明 hidden rerun 成功。

本地修复版模块：

`experiments/s53_candidates/per_molecule_failsafe/src/s39_dual_whole_db_listwise_postproc.py`

修复点只有：

- 在 `for mid in unlocked` 内增加 per-molecule `try/except`
- 单分子失败仅把该行恢复为原始 baseline 行
- 记录 `molecule_errors` 和 `molecule_error_records`
- 其余分子继续执行 overlay

### 1.2 400 分子无故障 parity：PASS

原始 S52a 与 failsafe 版在 400 分子、1,978 条谱上：

- submission hash 完全相同：`77b09166891cb9b2d320ffdbef167efcd10a2badb1e347c3f6cab44b0a1ba48e`
- changed rows：`203 == 203`
- Rank-1 changed rows：`77 == 77`
- candidate lists：完全相同
- failsafe 版 `molecule_errors = 0`

证据：

`experiments/s53_candidates/per_molecule_failsafe/parity400/parity_report.json`

### 1.3 混沌与异常注入：PASS

使用全陌生 ID、空谱、单峰谱、缺失碰撞能和人工单分子评分异常：

- 8 个分子全部保留
- 1 个注入异常被限制在目标分子
- 目标分子保持 baseline 行
- 其余存活分子继续执行 listwise 与 Rank-1 gate
- row order 与 ID 集合保持

证据：

`experiments/s53_candidates/per_molecule_failsafe_smoke_report.json`

注意：这只能证明**循环内单分子异常不会拖垮全表**。模型加载、bundle
发现、全局特征构造等循环外异常仍由顶层保护处理；这些不应被描述成已经
完全消除。

## 2. C01 / S52a 折间纯净度

### 2.1 S38/S39 研究特征来源

C01 主表不是 full-refit 部署权重直接产出的：

- 研究特征使用 `w384l6_f0_np4`、`w512l8_f0_np4`、
  `s39_f0_v2_h1024_s42`、`s39_f0_v2_h1280_s137`
- 这些是 fold-0 validation checkpoints
- 生产 bundle 才使用 `full_np4` / `full_v2` refit 权重

### 2.2 原始 fold identity 反查

对 690 个 S52a 诊断分子，按 truth `metric_key` 映射回 S38/S39 的
`data/s38_specbienc_cache/molecules.parquet`：

| 类别 | 数量 |
| --- | ---: |
| 原始 fold0 validation（无上游训练污染） | 689 |
| 原始 fold1–4 train（被 f0 checkpoint 见过） | 0 |
| 不在训练缓存的未映射 key | 1 |

因此：

- 5 个 `audit_fold` 只是下游 C01 LambdaRank 的 scaffold cross-fitting 折，
  不是上游 S38/S39 的训练折
- 689 个 clean 分子上 S52a 四 seed delta 仍全部为正
- 用户的 f0-vs-f1–4 泄漏警报在当前 690 行上**不成立**

证据：

`experiments/s53_candidates/core_fold_purity_report.json`

### 2.3 Clean 子集结果

四 seed S52a delta vs Keep1：

| seed | clean delta |
| ---: | ---: |
| 42 | `+0.059509` |
| 137 | `+0.058626` |
| 2027 | `+0.058289` |
| 20261212 | `+0.057156` |

这仍是 689 个原始 fold0 validation 分子上的研究证据，不是 hidden LB 保证。
生产 full-refit 与 f0 的 bridge Spearman 分别为 S38 `0.9156`、S39 `0.8911`，
属于“分布接近但不能等价复现”的风险，不应被写成精确 hidden 证明。

## 3. 已被现有证据否决的收官组件

以下组件不能放进“纯净首弹”：

| 组件 | 现有结果 | 裁决 |
| --- | ---: | --- |
| 旧 leader 固定退居 Rank-2 | 四 seed 平均 `-0.002151` | 禁止 |
| 简单跨模型族否决 | 同时阻断远多于错误替换的正确晋升 | 禁止 |
| 官方 key 出口去重 | MRR delta `0` | 不进入候选 |
| Nested isotonic / Platt gate | 所有校准阈值均不为正 | 禁止 |

尤其要纠正：**“旧 Rank-1 保底退居 Rank-2”不是零风险修正**。它虽然视觉上
更保守，但实测会显著伤害正确旧 leader，不能作为第一根的附加改动。

校准证据：

`experiments/s53_candidates/core_nested_calibration_report.json`

## 4. 互补离子对事件密度

对 P0 全部 6,979 条谱做强度 ≥1%、±5 ppm 的互补离子对筛查：

- 全部分子：669/1,492，`44.84%`
- 原始 fold0 分子：582/1,324，`43.96%`
- 随机 precursor 偏移 `7.5 Da` 的 null：18/1,324，`1.36%`
- 谱级实际覆盖率 `24.63%`，null `0.60%`

这说明事件不是纯随机噪声，值得继续做“候选图断键互补质量核验”；但它仍
只是一个待验证物理特征，不能直接进入两根提交。

证据：

`experiments/s53_candidates/complementary_ion_density_report.json`

## 5. 两根提交的收敛建议

### 第一根

只有在用户明确批准上传/推送后，才考虑：

`S52a + per-molecule fail-safe`

本地候选包已构建并通过静态与 20 分子 notebook-cell smoke：

- Kernel：`experiments/s53_candidates/casmi26-s52b-0532-wholedb-failsafe`
- Guard：`datasets/casmi26-s52b-failsafe-guard`
- 状态：`LOCAL_READY_PENDING_APPROVAL`

不附加旧 leader Rank-2、跨族否决、key 对齐、校准或新的未过门槛特征。

### 第二根

暂不指定新模型。先看第一根真实分数和 commit/运行结果：

- 若 fail-safe S52a 仍精确贴住 `0.532`，优先检查 hidden rerun 是否仍有
  循环外异常或上游失败，不把第二发浪费在微小特征上。
- 若出现真实线上变化，再考虑一个满足以下全部门槛的候选：
  100% 候选覆盖、clean fold0 不退化、四 seed 正向、逐折稳定、显式超过 MDE。

当前没有任何新排序组件满足这组门槛，因此**第二根保持未分配**比用噪声填满
更符合收官风险控制。

## 6. 证据文件

- `experiments/s53_candidates/audit_core_fold_purity.py`
- `experiments/s53_candidates/core_fold_purity_report.json`
- `experiments/s53_candidates/build_per_molecule_failsafe.py`
- `experiments/s53_candidates/per_molecule_failsafe/build_report.json`
- `experiments/s53_candidates/smoke_per_molecule_failsafe.py`
- `experiments/s53_candidates/per_molecule_failsafe_smoke_report.json`
- `experiments/s53_candidates/dryrun_failsafe_400_parity.py`
- `experiments/s53_candidates/per_molecule_failsafe/parity400/parity_report.json`
- `experiments/s53_candidates/s52b_failsafe_candidate_manifest.json`
- `experiments/s53_candidates/s52b_failsafe_candidate_audit.json`
- `experiments/s53_candidates/s52b_overlay_cell_smoke_report.json`
- `experiments/s53_candidates/run_core_nested_calibration.py`
- `experiments/s53_candidates/core_nested_calibration_report.json`
- `experiments/s53_candidates/audit_complementary_ion_density.py`
- `experiments/s53_candidates/complementary_ion_density_report.json`

## 7. 外部动作记录

`external_actions = []`

未上传 failsafe guard dataset，未修改线上 dataset，未推送 Kernel，未提交
competition。
