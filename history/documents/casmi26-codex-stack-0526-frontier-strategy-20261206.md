只读审计完成：没有编辑、创建或删除 repo 文件，也没有向 Kaggle push 或提交。当前 UTC 时间 `2026-12-06 09:29`。

先给结论：**不要做“Cell 串联式堆叠”，要做“统一候选证据表 + 分层路由”的 Hybrid Alpha。** 公开 `0.524→0.526` 真正做强的是“只在该改的分子上改、只在同式异构体组内改、锁住 Rank-1”；S17 真正做强的是上游候选证据。二者不能无条件相加，尤其 `S2-v2 + vanilla FC + 6P` 会重复消费同一组 popularity、formula、ICE/GL 和 rank-prior 信号。

## 1. `0.517 → 0.524 → 0.526 → 0.540+` 的真实演进

| 版本 | 实际结构 | 真正解决的问题 | 仍存在的上限 |
|---|---|---|---|
| V66AG `0.517` | 检索、FRNet、APRIOR、UNIQ、NPX、E180X、VT、analog | 建立候选池和初排 | 后期覆盖和异构体仲裁弱 |
| Omer `0.524` | V66AG + formula overlay + AN2 + ICE/GL + STRAT | 识别出 late rerank 只在 `nonweak` 有效；`weak/restpos` 回滚 | 神经证据少；ICE/GL 偏正离子；仍然重排同一 Top-25 |
| `S12b=0.526` | S2-v2 + FLARE-v1/v2 Safe Residual | 用 DreaMS、FRNet、SetMLP、FLARE 提供新的连续排序证据 | 主要仍是全列表式重排；没有公开的 all-polarity group fusion |
| jnliang `0.526` | STRAT + vanilla FC + AN2 + ICE/GL + H1N1 + 6P/4P 同式融合 | 把异构体比较压缩到同式组 Rank 2–25；负离子使用 4-family neural fusion；Rank-1 在 6P 内硬锁 | 候选集合基本原样保留；没有真正增加缺失答案 |
| `0.540–0.575` | 无公开代码，只能从 LB 与本地误差预算反推 | 更可能是“新增 truth identity + 更强同式判别”，而非又一轮固定权重微调 | 不能假定它们用了私有数据；部分高分也可能是 124 个 public 分子上的运气 |

`0.524→0.526` 的代码事实非常明确：

- jnliang C36 先对完整 Top-25 跑 V10/V9/CrossPhys/V11，再做 vanilla formula-consensus、AN2、同式组 ICE+GL。
- 正离子权重是 `[0.25,0.25,0.22,0.10,0.10,0.08]`；负离子是 `[0.48,0.22,0.16,0.14]`。
- 6P 只重排 `_top25[1:]`，最后把原 Rank-1 放回，即 `FUSE_KEEP1=True`。
- `min_covered=2`，缺失模型分数不会被当作零分。
- STRAT 最后用 `submission_pre_overlay.csv` 恢复 weak 组，所以 weak 完全不受 FC/AN2/6P 影响。

见 [jnliang notebook](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/kernels/jnliang_casmi-e160-0524-strat-keep1-6p-h1n1/casmi-e160-0524-strat-keep1-6p-h1n1.ipynb:1) 与 [Omer 0.524](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/kernels/xuchentao_casmi26-0524-strat-nobg/casmi26-0524-strat-nobg.ipynb:1)。

`S17` 不是没有进步，而是走了另一条路线：

- [S17 C36](/root/autodl-tmp/enveda-casmi-2026/notebooks/submission/candidate-s17-v10-s12b-long-d2-dnx/casmi26-s17-v10-s12b-long-d2-dnx.ipynb:1) 是 108-feature 的 S2-v2，包括 `ice`、`gl`、`ice_gl_mean`、各通道 query 内 z/diff/rank-fraction/margin、FRNet、5-fold DreaMS、gated bio prior。
- 最终是 `0.35*base + 0.65*model` 的 Fréchet 锚定，然后做 T5 MS2-verified analog rescue。
- C37 再以 Ranks 2–10、KEEP1、TailLock 11–25 做 FLARE Safe Residual。

因此，`S17` 和 jnliang 各自都“证明了自己的机制”，但还没证明“两个机制相加会线性增益”。

公开 `0.526` 过不了 `0.540`，最硬的限制是：**它没有扩大候选集合**。NP250 本地证据显示 Top-25 包含 `200/250` truth，而 Top-100 包含 `230/250`；缺失答案和 Rank 2–5 错误共同构成主要损失。jnliang 的融合无论如何精细，也只能重新排列这 25 个已有候选。top tier 要跨过 `0.540`，必须同时拿到至少两类增量：

1. 把 Top-25 外的 truth 拉进来；
2. 对同式异构体做真正 groupwise scoring，而不是单候选独立打分后平均；
3. 覆盖负离子、formate、Na/K/NH4、多加合物；
4. 用一套 identity/scaffold-safe 的 meta-gating 决定何时启用这些干预。

公开分数 `0.575` 不能被当成纯架构差距。约 124 个 public 分子上，`0.002` 只相当于一次额外的 Rank-2→Rank-1。真正的 Gold 目标应按 `0.545–0.552` 设计，`0.550+` 是 upper quartile，不是中心预测。

---

## 2. Alpha vs Beta：代码级裁决

| 拓扑 | 期望 LB | 双重计数风险 | T4 时间 | 合规 | 裁决 |
|---|---:|---:|---:|---:|---|
| **Alpha-Clean**：Omer 0.524 + 我们的 C07/C10 + 公开 late policy + 我们的 FLARE/AP 作为内部通道 | 中央约 `0.530–0.538` | 最低 | 最低 | 最好 | 最稳的首发候选 |
| **Hybrid Alpha+**：C07/C10 → S2-v2 **替代** vanilla FC → 非 weak AN2/6P → STRAT | 中央约 `0.534–0.544`，0.550 仍偏尾部 | 中 | 中高，但可控 | 好，前提是最终去掉 jnliang 权重 | **风险调整后的首选** |
| **Beta**：S17-v10 + 公开 late-stage | 若 S17 实测 ≥0.534，原始上限最高；否则不应成立 | 最高 | 最高 | 取决于替换掉哪些第三方模型 | 只做 challenger，不做默认冠军 |

### `S2-v2 + FC + Outer ICE+GL` 会不会重复计算？

会，但不是运行时重复跑 simulator。

`S2-v2` 从 `frozen_candidate_evidence.parquet` 读取已经冻结的 `ice/gl`，再构造超过十种 query-relative 特征。它不会再次调用 ICEBERG/GLACIER。所以：

- **不会因为 ICE/GL 被二次计算而多花 1–2 小时。**
- **会在分数上二次消费相同证据**：rank prior、formula/bio-popularity、ICE/GL 在 S2-v2 中已经出现，随后 vanilla FC 和 6P 又以固定权重再次出现。
- `S2-v2 + FLARE residual + 6P 中再加入 FLARE` 也是重复计票，不能默认相加。

具体处理应当是：

1. **S2-v2 只能占一个角色**：  
   - `Alpha-Plus-A`：用 S2-v2 替代 vanilla FC，S2 的连续 `fused_score` 成为 6P 的基础 prior；或  
   - `Alpha-Clean-B`：保留 vanilla FC，完全不启用 S2-v2。  
   不要同时启用 S2-v2、FC 和 6P 的 rank prior。

2. **AN2 必须与 S2-v2 的 T5 去重**：  
   以官方 metric IK14 为键。若 T5 已经为该 molecule 插入 novel analog，则 AN2 不再插第二个 analog；共享候选可以移动，但只能插入一次。

3. **FLARE 只能进入一个位置**：  
   - weak 组：S2-v2 后、snapshot 前做 Safe Residual；  
   - nonweak：作为一个 consensus channel 进入 6P，且在组内做 z-score；  
   - 不要 weak 做完再在 nonweak 6P 中重复。

4. **保留连续 margin**：  
   jnliang 的 `rerank_multi` 基础 prior 是 `1/(rank+1)`，会丢弃 S2-v2 的连续 margin。Hybrid Alpha+ 应把 S2 `fused_score` 与 inverse-rank 归一化后共同作为 base prior，而不是只用新列表的顺序。

### 推荐的 Hybrid Alpha+ 顺序

```text
V66AG/Omer scaffold
  → our C07: DreamsFP-D2 + 2-seed DreamsNX
  → our C10: 0.65*Long + 0.35*v80
  → S2-v2 scored on all candidates
  → compute weak mask from actual artifacts
  → weak: FLARE-v1/v2 consensus Safe Residual, Ranks 2–10, KEEP1
  → snapshot weak and nonweak lists
  → nonweak only:
       deduplicated AN2
       same-formula ICE+GL H1N1
       6P/4P fusion with our FLARE + future All-Polarity model
       FUSE_KEEP1=True
  → STRAT restores weak snapshot
  → final validator
```

这比 Beta 更干净，因为它让 S17 的“上游新证据”和 jnliang 的“晚段选择性政策”各就各位，而不是把两个完整的 late-reranker 串联。

### 8.5 小时是否会爆

不会因为 S2-v2 重复调用 simulator，但很容易因为 **6P + 两个 T4 + ICE/GL budget** 逼近上限。

- `S2-v2`：几分钟级。
- `FLARE-v1/v2`：约 8–12 分钟。
- 真正的成本是 V10/V9/CrossPhys/V11 和 ICE/GL。
- jnliang 原版仍会对 weak 跑 late fusion，然后 STRAT 再丢弃。必须移植 rishabh 的 `ICEGL_SKIP_WEAK=True` 和共享 `weak_group.json`，才能拿到约 40% simulator 时间收益。参考 [skip-weak 实现](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/kernels/rishabhbafnaiiitd_casmi26-skip-weak-sims-guard-the-leader/casmi26-skip-weak-sims-guard-the-leader.ipynb:1)。

硬门槛应是：**T4 预计耗时超过 7.6h 就不进入 scoring smoke；必须保留至少 1h 恢复余量。**

### 唯一值得相信的离线证明测试

没有离线测试能“证明” LB，但可以证明“值得花一次 scoring submission”。测试必须使用同一候选池、同一 truth identity 和配对 bootstrap，不能直接比较不同分数的 notebook。

固定五组控制：

- `Omer 0.524`
- `jnliang 0.526` 离线 replay
- `S12b`
- `S17-v10`
- Hybrid Alpha+ 各个单变量版本

在 `P_CB=120`、`P_HARD=500`、`P_2K=2000`、`P_NP1500=1500`、`NP250` 上用官方 RDKit metric key 计算。开发集只能使用 P_HARD/P_2K 的训练折；P_NP1500 和 NP250 作为确认折；P_CB 作为外部 guard。权重选择和阈值冻结前不能看确认折。

建议预注册门槛：

- Pooled `P_HARD+P_2K+P_NP1500`：相对 **S17 和 jnliang 两个控制**都 `ΔMRR ≥ +0.004`。
- 10,000 次 identity/scaffold cluster paired bootstrap，95% CI 下界 `>0`。
- 至少 4/5 outer folds 增长。
- P_CB 不得低于 jnliang 超过 `0.002`。
- 任一单面板不得下降超过 `0.003`。
- Rank-1 harm `≤0.005`；净 Rank-2→Rank-1 至少 `4/500` 分子。
- 除预注册 AN2/T5 外，候选集合必须完全不变；AN2/T5 必须按 IK14 去重，并单独报告 Recall@25。
- leave-one-channel-out 必须证明 FLARE、H1N1、S2-v2 各自有非负边际贡献。
- 任何时间保护触发、asset fallback、NaN score 或候选集合意外改变均直接 kill。

现有评测框架可从 [eval_shadow_lb_calibration.py](/root/autodl-tmp/enveda-casmi-2026/scripts/eval_shadow_lb_calibration.py:1) 开始，但本轮不应运行或写入仓库。

---

## 3. jnliang 四个 CC0 模型的合规性，以及下一代模型选择

我通过只读方式核对了四个数据集的文件清单。V10/V9/V7/V11 都是：

- `best_validation_*.pt`
- `final_*.pt`
- inference kit
- 没有 trainer
- 没有训练数据 manifest
- 没有完整 loss、采样、fold 和 optimizer 说明

所以它们可在本地实验或离线 oracle replay 里使用，但**不能作为 prize final 的必要组件**。CC0 metadata 只解决授权字段，不解决 host 要求的“原始训练代码 + 允许的可复现训练数据链”。官方规则要求 winner 的软件必须能够生成 winning submission，并包含 training code、inference code 和计算环境；相关裁决策略见 [prize eligibility discussion](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745072) 和 [official rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules)。

### 架构差异

- **V10 FwdFrag-GPS**：21.3M，d=384。6 层局部 GINE 与 3 个全局 atom-attention block 交替；枚举 graph cleavage/fragment；每个 fragment 带 11 个物理特征；14 个 ion channel，其中 Na/K 和 8 种 rearrangement 由 fragment 的精确 C/O/N 元素门控。它预测 fragment-channel intensity，再用 entropy similarity 和 sqrt-cosine 评分。
- **V11 IsomerCrossPhys**：约 11–12.3M。最多 4 张谱、每张 32 峰联合 self-attention；3 层 peak↔atom physics cross-attention；一次性输入同一 formula 的 K 个候选形成 slate，输出候选间相对 logits。它不是“每个候选独立打分后平均”，这是它最重要的结构差异。
- **我们的 FLARE-v1/v2**：v1 2.92M；v2 7.32M、120 peaks、d=256、3 peak layers、3 bidirectional cross layers、5 GINE layers。v2 有 24 个生物中性丢失中心形成的 pairwise Δm/z attention bias，以及 source/instrument/polarity/adduct/CE FiLM。它擅长 observed peak ↔ candidate substructure 的细粒度判别，但没有 V11 的“候选集合内部竞争”。见 [FLARE-v2 架构](/root/autodl-tmp/enveda-casmi-2026/src/rawpeak_flare_v2_arch.py:1)。
- **Hukum ForwardMS2DualGridGINE**：6 层 GINE + 4,263-bit Count Multi-FP，adduct/CE/instrument FiLM；输出两套 4,096-bin 分布：fragment grid 和 neutral-loss grid；覆盖负离子、formate、Cl、Na/K/NH4 等。它比 FLARE 更像真正的 forward simulator，但每个候选仍是独立预测后比较，也没有 V11 的 joint slate。当前 `is_tims` 是 instrument shortcut，必须删除或消融。见 [Hukum notebook](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_joint_recon/kernels/hukumjailer_casmi26-forward-ms2-alladduct-fold0/casmi26-forward-ms2-alladduct-fold0.ipynb:1)。
- **Multi-FP + UltraMS**：更偏 embedding/metric learning。Multi-FP 增加结构目标空间，UltraMS 增加无监督谱图表示；两者通常仍是单候选或 pair scorer，不直接建模同式异构体集合。

### 单个架构的最高 marginal gain / GPU-hour

我会选：**Same-Formula Set-Isomer Cross-Attention，但不要原样重训 V11。**

具体应是轻量 `SetPool-25S`：

- 复用现有 FLARE-v2、Long、v80 的候选 embedding 和 raw Spectrum tokens。
- 每个 query 同时输入同一 formula 的 `K≤25` 候选。
- 2–4 层 permutation-equivariant set attention，pairwise Tanimoto、formula、neutral-loss 和 adduct/polarity bias。
- 输出 K-way listwise logits；训练目标为同式 truth index，而不是独立 BCE。
- 推理时 KEEP1 或只允许 R1 replacement 的高置信 gate。
- 首折预算 `8–12 GPU h`，先跑 20k steps；3–5 折成功后再做第二 seed。

理由是本地的最大可恢复空间在 Rank 2–5 和同式异构体，而现有 FLARE 是 pair scorer，Hukum 是单候选 forward simulator；这个模型补的是两者都不具备的“相对竞争”。

All-Polarity Forward-MS2 是第二优先。一个 fold 约 `3.5–6 GPU h`，但真正 ICE/GL 盲区只有测试集约 `7.25%`，现实边际上限较低。它适合作为后续第五通道，不适合作为今晚唯一主赌注。

UltraMS 应做便宜 probe，而不是训练整条新 backbone：冻结 UltraMS，训练小 head，在现有 Top-25 上看边际增益和与 Long/H1 的相关性。GNPS CC0 则属于 CPU/数据覆盖方向，不应占 GPU。

---

## 4. Two-Track 执行计划，从今晚开始

### 接下来的 0–2 小时

现在距离 Dec 7 23:59 UTC 约 `38.5h`。官方 Overview 明确列出 Dec 7 为 Entry/Team Merger deadline；我没有在公开 rules/overview 找到单独的 “External Data Disclosure” 字段，因此应把它作为**保守的披露冻结线**处理，而不要在没有 host 原文时把它写成官方新 deadline。官方页面：[overview](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview)。

**0–20 分钟：先做 blocker audit**

- 检查最新 S17 T4 receipt。当前 workspace 里可见的 smoke 仍显示 `Missing Wave-10 assets ... emb=False` 和 D2 import fallback。若没有更新的 clean receipt，S17 只能标记为“planned 0.536”，不能作为已验证冠军。[失败日志](/root/autodl-tmp/enveda-casmi-2026/remote_outputs/s17_v10_v3_smoke/kernel_v3.log:1)
- 冻结 parent hashes、checkpoint hashes、dataset versions、license 和训练代码是否存在。
- 列出 external-data allowlist：competition train、PubChem/COCONUT、GNPS CC0、MassBank CC0、E180 dev-only、自己的 weights；NIST/METLIN/NIST-derived 明确排除。

**20–120 分钟：Track 1，不训练，先做离线 replay**

- 生成 `Omer 0.524`、`jnliang 0.526`、`S12b`、`S17-v10`、`Alpha-Clean`、`Alpha-Plus` 的统一 rank-state 表。
- 统计每个分子的 `truth@1 / truth@2–5 / truth@6–25 / missing`。
- 先跑只读的候选集合审计：S2 与 AN2 的 IK14 重叠、AN2/T5 双插入、library_max 0.825/0.90 guard 差异。
- 在 P_CB/P_HARD/P_2K/P_NP1500 上评估固定权重版本，不做任何 LB 拟合。

**20–120 分钟：Track 2，启动唯一 GPU 主赌注**

- 构建 Set-Isomer data pack：官方 metric key、K=16/25、同 formula、identity/scaffold folds，排除 P_CB、P_HARD、P_2K、NP250 全部 truth/candidate identity。
- 跑 500-step smoke，记录 step/s、VRAM、NaN、候选取样和 leakage audit。
- 只在这个 smoke 通过后才启动 20k-step Fold-0。
- CPU 同时跑 GNPS Community 的直接库去重和 truth@25 潜在覆盖审计；不要占 GPU。

**明确不要开始：**
- 不要同时开 Hukum、H1-MultiFP 和 Set-Isomer。只有一块 4080，三个大模型并行只会全部变慢且验证不清。
- 不要把 jnliang 四个 checkpoint 放进 final path；它们最多是离线 ceiling/oracle。
- 不要花 scoring submission 验证尚未通过 paired bootstrap 的 cell 串联。

### 之后的顺序

| 时间 | Track 1 | Track 2 |
|---|---|---|
| Dec 7 | 完成 Alpha-Clean 与 Alpha-Plus 的 offline paired gate；若 S17 有真实 clean score，再比较 Beta | Set-Isomer Fold-0 训练；GNPS Class-1 recall probe |
| Dec 8 | 首个通过的 Hybrid Alpha 做 T4 smoke；只有 clean receipt 才讨论 scoring | Set-Isomer downstream Top-25 gate：`ΔMRR≥+0.003`、CI>0、Rank-1 harm≤0.005 |
| Dec 9 | 若 Alpha 通过，提交一个单机制 scoring shot | 通过则扩展 Fold-1；否则切换 H1-MultiFP 25k pilot |
| Dec 10 | 根据真实 LB 修正 Alpha，不调公开固定权重 | H1-MultiFP 100k 仅在 25k slope 为正时继续 |
| Dec 11 | 冻结最终 Algebra：S2/C10/D2/NX 的贡献表 | 若 Set/H1 都失败，才做 Hukum all-adduct 单折 |
| Dec 12 | 两个 finalist：full-prior champion + low-prior/Pure-MS2 hedge | 不做新架构，只做复现和 runtime |
| Dec 13–14 | 冻结、选择、格式/许可审计 | 只允许故障恢复 |

最终建议只有一句话：**Hybrid Alpha+ 是风险调整后的冠军主线；Beta 是条件挑战者；真正有 0.550 上沿的是 Alpha 主线再叠加一个我们自己的 Same-Formula Set-Isomer 模型，而 S2-v2、vanilla FC、FLARE 和 6P 必须被放进同一张受约束的证据表里，不能各自串行“再重排一次”。**