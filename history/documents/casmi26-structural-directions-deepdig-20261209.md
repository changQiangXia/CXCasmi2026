# CASMI26 结构性方向深挖（2026-12-09 03:40，cdx(xhigh) + skills + 公开情报）

原文：
- 第一轮（误差预算 + A1–C1）：`experiments/s33_research/cdx_unexhausted_directions_reply.md`
- 第二轮（15+1 条结构性方向）：`experiments/s33_research/cdx_deep_structural_dig_reply.md`
- 公开 notebook 拉取：`experiments/public_intel_1209/`

## 0. 新事实
- 实时 LB：#1 0.578 / #2 0.575 / #3 0.574 / #20 0.546；我们 0.531，差 0.047。公开 notebook 中没有已核实超过 0.531 的方案。
- ICE-blind 只有 29/400（7.25%），ICE+GL 双盲 27/400，其中 25 个只有负离子谱。成因依次是 `covered_only`（仅正离子 [M+H]+/[M+Na]+）、同分子式候选 < 2、时间预算。**"给 ICE-blind 补跑 ICEBERG"价值很低**，因为 ICEBERG 本身不支持负离子。
- 可见测试 400 分子：1,213 张谱（每分子 3.03 张）；353 个分子有多档 CE，295 个同时有 20/40/60 eV；97 个双极性、27 个仅负离子、55 个只有一张谱；全部来自 timsTOF。
- 注意：cdx 报告"400/400 真值 IK14 在 enveda-180 训练结构中"。可见 test.parquet 是占位样本，很可能就取自训练集，这一点**不能外推到隐藏集**。谱图结构统计（CE/极性）仍可作为参考，但隐藏集规模和分布要单独验证。
- `frozen_candidate_evidence.parquet` 只有 12 个分子真实经过上游处理，不能用来统计各通道的 provenance。

## 1. 16 条新结构性方向（按维度）
| # | 维度 | 方向 | 作用块 | 估益 | 现实性 | skill / 证据 |
|---|---|---|---|---|---|---|
| 1 | 召回 | 多母离子 RANSAC：多张谱联合求解 neutral M、加合离子、源内丢失 | A | +0.002~0.006 | 25–35% | adduct-mass、SIRIUS 单体规则 |
| 2 | 召回 | SIRIUS 分子式 beam：Top-5~10 分子式后验 → 按分子式检索 → 边缘化 | A | +0.003~0.009 | 20–30% | `sirius` skill；SIRIUS4 MAP |
| 3 | 召回 | 同位素包络作为分子式硬过滤 | A/R1 | +0.001~0.004 | 20–25% | SIRIUS 同位素元素检测 |
| 4 | 谱图 | CE 轨迹 hazard 模型（20→40→60 eV 断键顺序） | R1/T | +0.002~0.006 | 30–40% | ICEBERG CE-aware；公开 swx7ppj |
| 5 | 谱图 | 双极性互证（共享 neutral M / 共享中性丢失 / 酸碱位点） | R1 | +0.001~0.004 | 25–30% | 公开 swx7ppj 按组裁决 |
| 6 | 谱图 | 跨 CE 重复峰支持度（soft peak support） | R1/T | +0.001~0.003 | 20–25% | LLM-SE 分层 |
| 7 | 物理 | SIRIUS 碎裂树 ↔ MAGMa 断键树的树级对齐 | R1/T | +0.002~0.005 | 20–30% | `sirius` + `magma` skills |
| 8 | 物理 | 位点条件中性丢失语法（只在候选含糖苷/硫酸/磷酸位点时检查） | R1 | +0.001~0.003 | 20–25% | `neutral-loss-lookup`；MS2Analyzer |
| 9 | 先验 | NP family 的 EM/BBSE 标签迁移校正 | R1/T | +0.001~0.004 | 25–35% | Eedi 3rd 先验探针（只取无监督版） |
| 10 | 转导 | 全局身份分配（Sinkhorn / 一分子一结构） | R1 | +0.001~0.003 | 30–40% | CZII；公开 UNIQ |
| 11 | 转导 | 测试邻域 rank matching（BT-4 邻居内分 regime 校准） | R1/T | +0.002~0.005 | 30–40% | CZII @christofhenkel 严 11 |
| 12 | 分诊 | 按 expected ΔRR/秒 的预算调度器（knapsack） | 放大器 | +0.0005~0.002（放大 2/4/7 的兑现率 30–60%） | 60–75% | LLM-SE 5th、Eedi |
| 13 | 训练 | 生产漏斗硬负例 listwise cross-encoder | R1 | +0.003~0.007 | 15–22% | LLM-SE 3rd tuned reranker +0.015 |
| 14 | 数据 | GNPS/MoNA 查询扩展（母体 + delta 生成候选，不直接定 Rank-1） | A | +0.002~0.006 | 20–30% | `gnps`/`mona` skills（离线建库） |
| 15 | 决策 | 整张列表的 expected-RR 排列 | T/R1 | +0.001~0.003 | 25–35% | AI4Code 2nd |
| 16 | 情报 | 按来源统计"新增真值身份"的覆盖矩阵（不按分数叠公开链） | A | +0.003~0.010 | 15–25% | LLM-SE 1st（检索决定上限） |

## 2. 执行队列（按 expected gain / hour）
1. CE 轨迹 hazard（#4）—— 2h，可与出分并行
2. 邻域 rank matching（#11）—— 2h，可并行
3. 全局身份分配（#10）—— 1h，可并行
4. SIRIUS 分子式 beam（#2）—— 原型 4–6h，离线资源打包可并行
5. EM/BBSE 先验校正（#9）—— 2h，可并行

## 3. 出分后分支
- S33b > S32b 超过 +0.003：先做 #4/#11/#10
- S32b 涨、S33b 不动：#4 + #15
- 两者都在 ±0.003 内：#11、#2、#14，停止调 Rank-1
- 两者都不涨：只做 #1、#11、#14、#16，不再在现有 25 人名单上加规则

## 4. 红线
`Outer[7]` 永久冻结，只做下游修改；单次 LB 不分辨 ±0.005 的差异；每条方向必须先过 2 小时证伪门，才允许占用提交。
