# CASMI26 下一步执行判断 — 2026-12-12

## 输入

- Gemini Round-2 原文：
  `documents/casmi26-gemini-round2-advice-raw-20261212.txt`
- SHA-256：
  `6209de1c976d22d396da884f1c5cee49874777841256e4cedeb97c0ae28e47b3`

## 当前远程状态

- `S52a` Kernel v3：最后一次检查为 `RUNNING`。
- `cosmorin exact 0.532 control` Kernel v1：最后一次检查为 `RUNNING`。
- 两者都没有 competition submission。

## 本轮快速证伪

### 1. 旧 leader 锁 Rank 2 — KILL

Gemini 建议在解锁后强制把旧 Rank 1 放到 Rank 2。

四 seed 同折结果：

| seed | full unlock | old leader pinned R2 | delta |
|---|---:|---:|---:|
| 42 | 0.629148 | 0.627696 | `-0.001451` |
| 137 | 0.628927 | 0.626908 | `-0.002019` |
| 2027 | 0.627347 | 0.624939 | `-0.002408` |
| 20261212 | 0.625995 | 0.623269 | `-0.002725` |

四 seed 全负，平均 `-0.002151`。原因是 C01 对旧 leader 的尾部位置估计
通常优于硬钉 Rank 2。证据：

`experiments/s53_candidates/rank1_fallback_diagnostic.json`

### 2. 简单跨模型族否决 — KILL

896 个 gate events 的检查显示，错误替换并非由单一模型族虚高造成：

- 错误替换的平均支持：S38 `0.535`、S39 `0.556`、dual `0.546`、
  MetFrag `0.439`；
- 正确晋升的平均支持：S38 `1.605`、S39 `1.043`、dual `1.324`、
  MetFrag `1.726`。

两者高度重叠。任何简单“至少 2/4 支持”或“MetFrag 不得为负”规则都会同时
阻断远多于错误替换的正确晋升：

- `s38>0 & s39>0`：阻断 11 个 losses，但同时阻断 61 个 gains；
- `vote>=2/4`：阻断 3 个 losses，但阻断 26 个 gains；
- `MetFrag delta > -0.1`：阻断 9 个 losses，但阻断 43 个 gains。

因此不加入固定跨族否决。若继续做 head gate，必须是折内训练的轻量
Top-10 specialist，而不是手写投票。证据：

`experiments/s53_candidates/gate_support_events.json`

### 3. 官方评分 Key 重复 — 需要 serving 出口审计，但不能据此提分

在 P0 的 C01/S52 列表中，按官方 stereo-stripped tautomer InChIKey14：

- 每 seed 约 `111–112` 个列表存在重复 key；
- 每 seed 约 `1,365` 个 redundant slots；
- 单列表最多 `23` 个官方重复槽位。

但用官方 key 重算：

- C01 KEEP1：`0.569816`（label 口径为 `0.569725`）；
- S52a：`0.629238`（label 口径为 `0.629148`）；
- 去重并从后续候选补位后：`0.629238 -> 0.629238`，没有 MRR 改善。

这说明重复槽位主要位于真值之后，实际 metric 没被影响；不能把它当成新的
提分方案。线上 serving 的 candidate union 已经按 official-eval key 做过
一部分去重，因此在拿到两个 commit 的实际 audit 之前不修改出口逻辑。

证据：

- `experiments/s53_candidates/key_duplicate_c01_diagnostic.json`
- `experiments/s53_candidates/official_key_mrr_diagnostic.json`

## 下一步顺序

1. 等两个 commit 完成，读取新的日志、`000-v66ag-proof.json`、
   `s39_overlay_audit.json` 和输出文件。
2. 先确认 control 是否仍产生 exact-0.532 行为，以及 S52a 的 gate 是否在
   Kaggle serving 中按预期触发、library lock 和 candidate invariants 是否
   保持。
3. 对 S52a 的实际 400-molecule run 做 official-key duplicate census；
   只有 serving 出口确实存在冗余槽位时才修 egress。
4. 若 S52a 只有轻微 gate 误换，下一实验才考虑 Head-only Specialist：
   - top-10 子集；
   - pair weight 使用 `abs(1/r_i - 1/r_j)`；
   - 加入 challenger-to-old-leader ECFP4 Tanimoto；
   - 5-fold、4 seeds、MDE `0.002`。
5. 不再执行：旧 leader 固定 Rank 2、固定跨族一票否决、全局 Hungarian、
   MMR、query-level QA 特征。
6. 最终两份提交的候选组合：
   - exact-0.532 control 作为已知基线/风险保底；
   - S52a 作为条件式 Rank-1 unlock 主攻；
   - 在用户明确批准前，只做 Commit，不 Submit。
