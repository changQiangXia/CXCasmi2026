# CASMI26 Gemini Round-2 18 方向复核与实验裁决

日期：2026-12-12  
状态：本地研究记录；未上传数据集、未推送新 Kernel、未提交竞赛。

## 1. 输入与口径

- 原始 18 方向：
  - `documents/casmi26-gemini-round2-18-directions-raw-20261212.txt`
  - SHA-256：`3bfbeed1333e9c295bdd10e9057f10e196c4af89b427269e374bad087ea03728`
- 主验证面：690 个 P0 分子、61,626 个候选行、5 个 Bemis-Murcko scaffold folds、4 seeds。
- 主指标：KEEP1 MRR@25。
- 当前生产对照：
  - C01 seed-42：`0.5697252635278952`
  - S52a 四 seed 平均：`0.6278542488517107`
- 预注册记录：`experiments/s53_candidates/gemini_round2_plan_tracker.json`

## 2. 已执行实验

### 2.1 Top-10 截断标准化 gate：KILL

直接把 `top1_score - old_leader_score` 除以池内 Top-10 标准差或 IQR，
再沿现有 `lib_max < 0.80` gate 使用。

四 seed 平均相对 S52a：

- Top-10 std：`-0.004408`
- Top-10 IQR：`-0.004166`

Top-10 标准化确实降低了 Rank-1 错误替换，但也显著减少了正确晋升。
这不是 margin 尺度没有差异，而是当前 `0.5` 原始分差门控已经优于该稳健
尺度。

### 2.2 Top-8 结构核密度硬门槛：KILL

以 `dual_score_z` 排序的 Top-8 为锚点，用 ECFP4 Tanimoto 和 Murcko
等同关系计算 softmax 加权结构支持。要求挑战者支持不低于旧 leader。

四 seed 平均相对 S52a：`-0.018388`。

- Rank-1 错误替换从 `13–15` 降到 `5–6`
- 正确晋升同时从 `90–93` 降到 `56–59`

结构共识能识别一部分假孤立点，但不能作为硬否决。

### 2.3 结构核密度作为 LambdaRank 特征：KILL

加入以下 label-free 特征后重训 C01：

- ECFP4 Top-8 support
- support centered / rank percentile
- Murcko Top-8 support
- Murcko support centered

四 seed 平均相对 C01：`-0.0004609`，`0/4` seed 为正，逐 seed fold wins
仅 `1/5、2/5、3/5、3/5`。

### 2.4 E1 多谱特征与缺失掩码：standalone KILL，保留诊断臂

从 6,107 条 P0 谱和 `e1_frozen_spectra.parquet` 构造：

- `e1_mean/max/min/std/range`
- peak-count 加权均值
- `n_spectra_log`
- 显式 `e1_missing`

覆盖 14,671/61,626 候选行（`23.81%`），但 690/690 分子均至少有一个
候选命中；未命中保留为 LightGBM NaN，并配合缺失指示列。

结果：

- KEEP1 standalone 四 seed 平均相对 C01：`+0.000485`
- 3/4 seed 为正，但 fold wins 为 `2/5、2/5、5/5、2/5`
- 不足预注册 MDE `0.001`

把它接入现有 S52a gate 后：

- 四 seed 平均相对 S52a：`+0.001381`
- 3/4 seed 为正
- fold wins：`3/5、3/5、2/5、4/5`
- 每 seed 同时改对/改错约 `34–44` 个分子

该组合平均过 MDE，但逐折不稳定且 churn 很高。只保留为后续校准诊断臂，
不作为生产候选。

### 2.5 单向 uniqueness 退让：NO-OP

按 Gemini 的“强 A / 弱 B、同一 Rank-1 结构”规则检查：

- 每 seed 仅 `1` 个 qualifying event
- 四 seed 均无分数变化

候选级唯一性先验在这个测试集上仍过于稀疏。此前全局匈牙利和 full uniqueness
均为负，本轮支持彻底封存该方向。

### 2.6 Hard-isomer Top-3 tie-breaker：KILL

每折只训练“真解 vs 当前主模型 Top-3 内最强错误异构体”，4 seeds OOF 后用
概率差否决 S52a Rank-1 unlock。

所有阈值四 seed 均负；最好的最佳阈值平均仍为 `-0.004254`。它能把错误替换
从 `13–15` 降至约 `8–12`，但会阻断更多正确晋升。690 个 query 不足以支撑
这个二阶段分类器。

### 2.7 `+1.00335 Da` 同位素伴峰清洗：物理缺陷成立，分数改进不足

当前 MetFrag-lite：

- `+1H` 平移：`1.007825032 Da`
- `13C` 伴峰：`+1.003354835 Da`
- 默认容差：`0.005 Da`

两者相差 `0.004470197 Da`，因此 `M+1` 同位素峰可被“完整母离子 + H”在
容差内解释。

按 `±3 ppm`、相对强度 `<0.35` 清洗强峰右侧同位素伴峰：

- 853/2,588 条 P0 谱发生改变
- 删除 8,378 个峰
- 被删除的归一化强度约 `1.16%`

重训 C01 后四 seed 平均相对 C01 为 `+0.000249`，低于 MDE；接入 S52a gate
平均为 `-0.000198`。因此不改变生产排序，但应把“同位素峰先折叠再物理解释”
保留为后续正演/碎片打分器的正确性要求。

环内单键检查当前实现是安全的：`_emit_components` 只在断键后图分裂时输出
碎片，单断一根环键仍保持连通，不会把未改变分子量的环片段当裂解产物。

### 2.8 Asymmetric Soft-Tversky：fold-safe 结果全负

本地 RTX 4080 对完整 P0 的 1,321 个可评分分子重新生成 FPNet logits，并
在 690 个候选验证分子上测试 FN-heavy / FP-heavy Tversky。

表面上，非 fold-safe `ab` checkpoint 的 FN-heavy 差值 `>0` 给出四 seed
均为正的 `+0.003786`；但来源审计表明：

- `fpnet_fold0.pt` 是唯一 fold-safe checkpoint
- `casmi26-v3-models/fpnet_0.pt` 与 `fpnet_1.pt` 不是 fold-safe OOF 模型

只使用合法 `f0` checkpoint 时，所有阈值均为负，最好的
`f0_fp_heavy_delta > -0.05` 也只有 `-0.001271`，`0/4` seed 为正。

因此 Soft-Tversky 方向暂不成立；必须先把 FPNet 训练成完整 5-fold
fold-safe 版本，才能重新评估。

## 3. 静默回退审计

证据：`experiments/s53_candidates/silent_fallback_audit.json`

S52a overlay cell 的顶层逻辑为：

```python
try:
    _s39_overlay_run()
except Exception:
    _s39tb.print_exc()
    if not globals().get('IS_RERUN'):
        raise
    print('[S52a] Unexpected error in rerun: base 0.532 submission.csv kept unchanged!')
```

异常注入实验确认：

- hidden rerun 中异常被吞掉
- 上游 `submission.csv` 被保留
- 不写 `s39_overlay_audit.json`
- commit 页面仍可显示成功

因此，`0.532` 本身不能证明 S52a overlay 在 hidden rerun 真正执行。判断依据
必须是有无审计文件和以下字段：

- `listwise_enabled == true`
- `listwise_applied > 0`
- `listwise_rank1_gate_enabled == true`
- `listwise_rank1_gate_changed == listwise_rank1_gate_fired`
- `listwise_failed == 0`
- `input_sha256_verified > 0`
- `timed_out == false`

可使用：

```bash
.mamba-repro312/bin/python experiments/s53_candidates/audit_silent_fallback.py \
  --outputs <downloaded-kaggle-output-dir>
```

缺失 `s39_overlay_audit.json` 时，应判为
`SILENT_FALLBACK_OR_AUDIT_MISSING`，不能把该次结果当作 overlay 生效证据。

## 4. 未执行方向的优先级

| 方向 | 当前裁决 | 原因与下一步 |
| --- | --- | --- |
| Set-Transformer 列表重排 | HOLD | 690 query 太少；只有软特征先过 MDE 才值得训练 |
| Top-5 Bradley-Terry | LOW | 既有 pairwise logistic 曾严重失败；先解决标签稀疏与高方差 |
| Isotonic / Platt 校准 | NEXT-CHEAP | 仅做折内校准；检查概率差能否稳定替代原始 margin |
| 2-Switch / regio walk | HOLD | 先证明“真解不在初始池”子集的 recall ceiling 足够高 |
| Soft-Tversky | KILL（当前证据） | fold-safe `f0` 全负；`ab` 正信号来自非 OOF checkpoint，不能采信 |
| Atom-Pair / topological torsion | LOW | 新训练头成本高，当前没有候选级信号支持 |
| 互补离子对 graph-cut | NEXT-PHYSICS | 先统计 P0 中可检测互补峰对密度，再决定是否实现 |
| Neutral-loss retrieval | NEXT-PHYSICS | 必须构造无泄漏训练谱库并做官能团近邻投票 |
| Congener one-hop propagation | DEFER | P0 是否含同批次同系物边尚未证明，可能无法可信验证 |

## 5. 当前决策

1. 不因本轮 18 方向替换 S52a，也不孵化新的生产 Kernel。
2. 先等待两个 commit 输出，优先检查 `s39_overlay_audit.json`；control 与
   S52a 同时精确 `0.532` 时尤其不能跳过该检查。
3. 若 S52a 确有 overlay audit，下一轮最便宜的确认实验是折内概率校准；
   若 audit 缺失，先修 observability，不讨论模型增益。
4. 物理路线优先做互补离子对与 neutral-loss 的“事件密度 + 无泄漏机制”筛查，
   不直接进入生成/重训练。

## 6. 产物

- `experiments/s53_candidates/run_gemini_round2_cheap.py`
- `experiments/s53_candidates/gemini_round2_cheap_report.json`
- `experiments/s53_candidates/gemini_round2_oof.parquet`
- `experiments/s53_candidates/run_hardiso_gate.py`
- `experiments/s53_candidates/hardiso_gate_report.json`
- `experiments/s53_candidates/run_isotope_clean_metafrag.py`
- `experiments/s53_candidates/isotope_clean_metafrag_report.json`
- `experiments/s53_candidates/run_soft_tversky_gate.py`
- `experiments/s53_candidates/soft_tversky_gate_report.json`
- `experiments/s53_candidates/fpnet_p0_all.npz`
- `experiments/s53_candidates/audit_silent_fallback.py`
- `experiments/s53_candidates/silent_fallback_audit.json`
- `experiments/s53_candidates/gemini_round2_plan_tracker.json`
