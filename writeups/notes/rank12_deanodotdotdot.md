# #12 Solution Note: deanodotdotdot (Solo) — `0.447 Private`

- **Final Rank**: **#12 (Solo Gold)** | **Private LB**: **`0.447`** (`Public 0.510`；未选最高 **`0.449`**)
- **Writeup Title**: *12th Place Solution: DreaMS, GLACIER, and the Bitter Lesson*
- **Original Link**: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/12th-place-solution-dreams-glacier-and-the-bitter
- **Open-Source Repo**: https://github.com/deanodotdotdot/casmi-2026 | Release 权重 (`16.4 GB`): https://github.com/deanodotdotdot/casmi-2026/releases/tag/final-submission-inputs
- **Raw Copy**: [`../raw/rank12_12th-place-solution-dreams-glacier-and-the-bitter.md`](../raw/rank12_12th-place-solution-dreams-glacier-and-the-bitter.md)

## 核心突破：90.5M 检索库 + 9.8M timsTOF 合成谱 + 9 大家族 + 近异构体物理诊断

1. **The Bitter Lesson（算力+合成数据+诊断驱动）**：
   - 全流程演进从 `0.188 → 0.510 Public / 0.447 Private`，其中**单次最大暴涨（`+0.084` Public）来自用 GLACIER 模拟 `326 万` 条未测分子谱图重训 DreaMS**（后期扩至 **`980 万` 条 timsTOF 微调正/负离子 GLACIER 合成谱**！原公开 GLACIER 权重含 0 条负离子谱，作者用 ~29 万负离子谱微调出原生负离子 GLACIER，单步再涨 `+0.036`）。
2. **两大极具洞察力的物理诊断实验**：
   - **"大海捞针"压测（99 个未见 Enveda NP 放进 1,000–10,000 个同式干扰物中）**：集成模型在 10,000 候选池中仍拿到 **40% Top-1 / 67% Top-25**（1,000 池达 **80% Top-25**）——直接证明未知分子的核心瓶颈是**候选生成召回**而非排序识别！
   - **29,000 对近异构体物理诊断**：扰动/拼接峰高实验证明，共享峰的高度差与 `<5%` 微弱峰几乎无助于区分近异构体；**真正区分异构体的是 `m/z ≥ 150`、`强度 ≥ 5%` 的中高质量排他性特征峰的有无（80% 强峰来自异构体独有碎片）**——且 GLACIER 会模糊这类差异，直接催生了 `F7-AnaCross`、`FIORA-G3` 与 `RingExo-416`！
3. **九大自研/精调模型家族 + 6 阶段流水线**：
   - **索引与反应库**：`90.5M` 结构索引 + `2.24M` 参考谱 + `1.11M NP × 277 生物反应` Stage 6 库外生成；
   - **模型阵容**：
     1. `ens4`（DreaMS 7L 预热 + 4096-FP 对比排序器，InfoNCE + 同式硬负例）；
     2. **`FLARE v1+v2`（各 99.9M，ColBERT 风格双向 Peak↔Atom MaxSim 精排，占核心融合 `42.4%`！）**；
     3. `W13-C1 v2`（子分子式 Transformer + 5,286-bit FP + Graphormer MaxSim）；
     4. **`F7-AnaCross`（6.7M，实测类似物跨峰交叉注意力 + 盲孪生校准 `z = real - blind`！）**；
     5. `GLACIER v2`（pos+neg timsTOF 微调 + Stage-3 硬异构体对比损失）；
     6. `ICEBERG 2.1`（timsTOF 微调，`[M+Na]+/[M+K]+` 补位）；
     7. `FIORA-timsTOF v2`（16.0M 从零训练）；
     8. **`FIORA-G3`（27.6M 无立体特征，专打非 Na/K 加合物）**；
     9. **`RingExo-416`（30.5M 含显式 SSSR 环超节点 + 线图消息传递，专打 `[M+Na]+/[M+K]+` 碱金属加合物！）**——终局日加入 `FIORA-G3 + RingExo-416` 公榜仅 `+0.002`，Private 却暴涨 **`+0.010–0.012`**！
   - **方差锁定融合（`combiner_v2`）**：跨扫描 `LogSumExp` 池化 + `stdR == 1.0` 严格方差锁定 + 谱熵 `≥0.75`（小分子 `≥0.80`）参考库晋升；Stage 6 新候选仅按 margin 拼接，永不伤 Rank-1。
4. **防自欺评估基建**：防篡改冻结裁判脚本 `judge.py`（10,000 次配对自助法 95% CI 输出 `KEEP/DROP/INCONCLUSIVE`）+ `boardsim_ac` 虚拟榜单模拟器（从 1,700 未见 timsTOF NP 中抽 20 个 400 分子分层模拟榜）。
