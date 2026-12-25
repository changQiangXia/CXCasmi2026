## 审计结论先行

未发现五闸硬性 Fail 或已观测红项。`S19 v4` 具备明确硬回执，可作主候选；`S18a v2` 缺少部分硬门的独立可复核数据，只适合作为条件备用候选。

| Done Criterion | S18a v2 | S19 v4 | 独立审计依据 |
|---|---:|---:|---|
| Submission Freeze | **Pass** | **Pass** | 全周期 `kaggle competitions submit` 为 0；仅私有数据集上传和 T4 kernel push。 |
| Zero-NIST & Offline | **Pass** | **Pass** | 0 NIST 行；分别为 21/50、22/50 datasets；均 `enable_gpu=true`、`enable_internet=false`、`is_private=true`。 |
| Leakage | **Pass** | **Pass** | S18a 仅用 `best_validation_model.pt` 做 scaffold-clustered bootstrap；S19 使用 1,000 验证及 4,105 分子 triple-blind，367 个 novel-scaffold 与全部训练 scaffold 零重叠。 |
| Deploy Parity | **Warn** | **Pass** | S18a 未见“审计权重 SHA = 实际打包/运行权重 SHA”的显式配对；S19 精确锁定 `31044d6f...`，审计、部署及 T4 receipt 一致。 |
| Gate G1 Rank-1 Invariance | **Pass** | **Pass** | S18a `rank1_changed=0`、`tail_changed=0`、候选集不变；S19 所选 KEEP1 为 0 个 R1 harm，完整 rank blend 净额 +57/−11 仅作诊断，未作为提交策略。 |
| Gate G2 Dual-World RealPop | **Pass** | **Pass** | S18a RealPop `+0.07467 [0.05906,0.09081]`，Fold0 `+0.09420 [0.06062,0.12911]`；S19 对 S18a RealPop `+0.08036 [0.06586,0.09580]`，Fold0 `+0.05083 [0.02239,0.08086]`，PureMS2 同向。 |
| Gate G3 Unweighted Multi-Panel | **Warn** | **Pass** | S18a 嵌入回执只有 Val1000/Fold0，未给出 `P_HARD`、`P_2K`、`P_NP1500` 的逐折 4/5 向量，不能独立复核该硬门。S19 α=0.75：hard 5/5、tof2k 4/5、np1500 5/5；无 MaxEnt 选择。 |
| Gate G4 Attribution & SHA No-Op | **Pass** | **Pass** | S18a 仅改 Outer Cell 10，arm=0 与 S12b bit-exact；S19 arm=0 与 S18a bit-exact，38/39 cells 不变，缺失/损坏 SHA fail-hard，scale affine 为无常参线性对齐。 |
| Gate G5 Runtime Budget | **Warn** | **Pass** | S18a 仅有 T4 总耗时 44.3 min，未显式给出 400 分子“新增”时间。S19 预测新增 +0.75 min，T4 总耗时 48.1 min，均远低于 8.5 h 总上限。 |
| Scale vs `parallax_physical.py:119` | **Pass** | **Pass** | S18a 是参考分布；S19 将 H1P 9.00x 对齐至 1.00x，T4 `neural_fp mean/std=-0.00375/0.00813`，贴近 S18a 的 `-0.00370/0.00850`。但未直接回放 `neural_fp < -0.012` 分支。 |
| T4 Commit Smoke Parity | **Pass** | **Pass** | 两者均 `COMPLETE`、候选集精确保留、R1/tail 不变、400×2、0 null。S18a SHA `c9f896c0...`，S19 SHA `1fa7d6ce...`，均与各自 wave7 receipt 一致。 |

## 残余风险与限制

1. **端到端未本地回放。** `V66AG build_consensus + parallax_physical + ICE+GL` 的完整组合行为没有在本地重放；Scale 只完成了静态对齐、矩匹配及 T4 局部实证。
2. **S19 不是 100% train refit。** 权重基于 269,090/274,195，即 98.14% 分子；这是审计完整性优先的选择，但不是数据上限性能。若以后 refit，现有零漂移和硬回执全部失效，必须重审。
3. **`long` 权重存在验证/运行不对称。** 嵌入事实未将“本地审计 long weight SHA”与“Kaggle 实际 long 权重 SHA”显式配对，因此 S19 的 `Spearman(H1P,long)=0.6173` 可能在真实运行中轻微变化。
4. **12 分子与 400 分子覆盖不对称。** T4 的 `primary_ok_mols=12`、`outsider_ok_mols=12` 对模型路径是有效冒烟，但不能当作 400 分子全路径统计；400 分子层面的主要证据仍是输出集、hash、null 和 fallback 完整性。
5. **上游召回上限仍然存在。** 候选集精确保留意味着 S19 主要重排已有 wave7 候选；若隐藏集中正确答案不在原候选集，下游模型无法创造召回。
6. **公开榜迁移风险。** 所有 RealPop、novel-scaffold、timsTOF 和低光谱数实验只能约束分布风险，不能保证隐藏测试集上的公共榜增益，尤其存在 scaffold shift 和榜单噪声。
7. **S18a 硬门证据不完整。** G3、G5 及部署 SHA 配对没有达到 S19 同等证据等级；没有负结果，但不能将其提升为同等级主候选。

## 最终签署

- **S19 v4：`APPROVED_FOR_USER_SUBMISSION_DECISION`**
  - 作为主候选。五闸均有正向或零伤害硬回执，部署 SHA、Scale 对齐和 T4 输出完整性通过。
  - 本批准不代表性能保证，仅表示没有发现阻止用户作出提交决定的硬性问题。

- **S18a v2：`CONDITIONAL`**
  - 可作为 S19 之后的降级备用候选；若只有一次提交额度，不应使用它。
  - 若提交规范要求每个 Done Criterion 都必须有完整显式 Pass 回执，则必须先补齐其 G3、G5 和部署权重 SHA 配对，不能升级为主候选。

## 解冻后的精确执行顺序

1. **首先提交冻结的 `S19 v4`。** 不修改 notebook、数据、blend 或 affine；确认 400×2、0 null，并核对期望 SHA `1fa7d6ce40d1356d85fae6a48a2acd1ee3d504403c9e11f35f19bfcc00890edb`，记录公共榜分数 `P19`。
2. **其次提交冻结的 `S18a v2`，前提是仍有额度。** 不将其拼入 S19；核对 400×2、0 null 和 SHA `c9f896c048fcf4fc6cb629f60d4a6cb451ae9bfc5f5e9be0f3f4a794f2dcf785`，记录 `P18`。若只剩一次额度，仅保留 S19。
3. **最终榜单选择规则：** 只比较完整、无 null、SHA 正确的有效提交，选择 `max(P19,P18)`；不得用验证集分数覆盖更低的实际 LB。
4. **立即触发 S20 的精确条件：** 在至少一个有效 LB 后，若  
   `max(P19,P18) <= 0.526`，或 `P19 <= P18`（两者均有效），则立即启动 S20。
   - 第一条表示未超过 S12b 基准 `0.526`。
   - 第二条表示 S19 相对 S18a 的验证优势未迁移到隐藏测试。
   - 哈希、null 或运行失败属于操作事故：先按冻结件精确重放，不作为模型性能触发 S20。
5. **禁止项：** 不提交 Stage 3A 五个淘汰 arm、不启用 full-rank blend、不恢复 MaxEnt 总体选择。