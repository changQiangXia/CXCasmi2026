# Enveda CASMI 2026 — 失败总结（Postmortem）与 9 天反攻总规划

> **记录时间**: `2026-12-05 11:15+08`（`2026-12-05 03:15 UTC`）
> **协作制定**: Antigravity × Codex `v0.153.4`（Sessions: `01a243e4-3283-7ec0-8007-b5e9a151159c`, `01a24413-f98b-7c13-968d-012781cdf4b1`）
> **当前最佳锚点**: `S2-v2 = 0.524`、`S1-v2 = 0.523`；公开区最新基线：`mizero_safe / jiyuhao v214 = 0.522`（金牌线 `#23 ~ 0.537`，Top-10 `= 0.544`，`#1 = 0.574`，距离终榜 `2026-12-14 23:59 UTC` 剩余 9 天）

---

## 一、全链路公榜复盘（LB Chronology）

| 提交 | Public LB | 相对 `0.517` 基线 | 核心改动 | 归因裁决 |
| :--- | :---: | :---: | :--- | :--- |
| `baseline-0517` | `0.517` | `0.000` | 原版 V66AG | 初始底座 |
| `control-0521` | `0.521` | `+0.004` | kozykappa AS355 (`FUSE_KEEP1=True`) | 公开强锚 |
| `mizero / jiyuhao v214` | `0.522` | `+0.005` | V66AG + `formula_consensus` Overlay (Cell 35/52) + `ICE+GL` (`H1N1`, `0.5/0.5`, `FUSE_KEEP1=True`) | **公开最新高原底座** |
| **`S1-v2`** | **`0.523`** | **`+0.006`** | Pure-MS2 (`FRNet + frag_* + ICE + GL + base`), `0.35` 外锚, `TailLock(11-25)`, 0% Bio, 精确保留候选集 | **最干净 Pure-MS2 实证底座** |
| **`S2-v2`** | **`0.524`** | **`+0.007`** | `S1-v2` + `DreaMS-v2` + `3Fam-Frechet` + `Gated-Bio` + `TailLock(11-25)` + T5 | **当前最高实证锚点** |
| `S4-v3` | `0.514` | `-0.003` | `N1` + `DreaMS v2+v3` + `NP1500-L1` + `Top-100 Rescue` + `Dedup` (`exact_candidate_set=False`) | 破坏候选集导致下滑 |
| `S3-v3` | `0.507` | `-0.010` | `S4-v3` + Gated Bio | **Bio 第一次实证负收益 (`-0.007`)** |
| **`S7-v5`** | **`0.469`** | **`-0.048`** | Wave-5 (`bw=0.42, fr=0.10, ice_gl=0.0, w_omni=0.48, top_k=25, free_flip`), 0% Bio | **Stage-B 失控击穿 Rank-1** |
| **`S8-v5`** | **`0.464`** | **`-0.053`** | `S7-v5` + `0.07` MS2-gated Bio | **Bio 第二次实证负收益 (`-0.005`)** |
| **`S9-v6`** | **`0.447`** | **`-0.070`** | `S7-v5` + 无 PPM 过滤 `+25` 召回 + `two-isomer tanh` (`0%` base/FR/ICE/GL 权重) | **双杀再崩 `-0.022`** |
| `S10-v6` / `S11-v6` | `PENDING` | 预计偏低 | 沿用了同一套破损 Stage-B (`0.42/0.48, ice_gl=0, top_k=25, tanh=True`) | 绝不再沿用该 Stage-B |

---

## 二、法医取证核心结论（Root Causes）与永久封杀清单

1. **已排除实现事故**：`S7-v5` Cells `0..36` 与 `baseline-0517` 逐字节一致；本地回放 `wave5_runtime.py` 编码器一致性 `rho = 0.9924–1.0000`；排序符号与 `apply_top_k_tail_lock` 逻辑正确。
2. **核心裁决**：
   - **主因（可单独解释 `-0.048` 崩盘）—— Stage-B Rank-1 摧毁**：用 `1/(rk+1)` 丢弃连续基线信心分，Rank 1–2 仅差 `0.4168`，而 `w_omni=0.48` 只需 `0.868σ` 即可掀翻 Rank 1；同时丢弃 `ICEBERG+GLACIER`（`ice_gl=0.0`）、取消 `TailLock(11-25)`（`top_k=25`）、并把 Class-1 守卫从 `0.825` 放宽到 `0.90`。
   - **验证幻觉 —— 诱饵难度错配**：`timsTOF-2000` 随机诱饵 `max_decoy_Tanimoto = 0.342`（虚高到 `0.863`），而真实 `baseline-0517` Top-25 池 `max_decoy_Tanimoto = 0.562`，且 `Cohort B` 102 个未保护分子里 **91 个已在 Rank 1**，导致本地完全惩罚不了 Rank-1 乱翻。
   - **单模真刀比拼（`Cohort B timsTOF N=80`）**：`baseline-0517 (0.9521) > FRNet (0.7922) > FLARE-v1 (0.7730) ≈ FLARE-v2-Large (0.7646, Raw Mean) > GLACIER (0.7034) > DreaMS-v4 (0.6382) ≈ DreaMS-v3 (0.6367) > ICEBERG (0.6334) > DreaMS-v5 (0.6160) >> adduct_smarts (0.2093, 符号倒置!)`。
   - **未量化域偏移放大器**：隐藏/公开测试集（`input/test.parquet`）中位峰数 `230`（Cohort B 为 `41`），100% timsTOF、CE `{20, 40, 60}`。
   - **`S9-v6` 再崩 `-0.022`**：`two-isomer tanh` 给主锚/FR/ICE/GL 0% 权重，且 `+25` 召回池无 PPM 质量过滤。

### 永久封杀清单（本阶段严禁进入任何提交）
- ❌ Bio-prior（两次公榜实证 `-0.007 / -0.005`，除非未来硬异构体基准严格证明门控正收益）
- ❌ `DreaMS-v5` 作为主专家（硬近异构体上弱于 v3/v4）
- ❌ 符号倒置的 `adduct_smarts_total_compat_z`（`0.2093`）
- ❌ 无主锚权重的 `two-isomer tanh`
- ❌ 无 PPM 过滤的 Recall Rescue 或任意破坏基线候选集
- ❌ 用 `1/(rk+1)` 丢弃基线连续分数、无条件掀翻 Rank-1

---

## 三、Codex 审计通过的「有界双共识排列守卫」（`wave7_safe_residual.py`）数学规范

针对每个分子的有序候选列表 $C = [c_1, \dots, c_n]$（原始位次 $p_0(c_k) = k$）：

1. **前置不变量保护**：若 $n \le 2$、未处理（`not processed`）或 `library_max >= 0.825`，立即原样返回 $C$。
2. **唯一活跃窗口**：仅在 $A = \{c : 2 \le p_0(c) \le \min(10, n)\}$ 内计算归一化与重排（绝不把 Rank 1 或 Ranks 11–25 算进尺度统计，防止尾哨兵污染 MAD/IQR！）。
3. **窗口内稳健标准化**：对每个参与引擎 $e$（`S12`: `FLARE-v1, FLARE-v2`；`S13`: `FRNet, FLARE-v1, FLARE-v2`）：
   $$\text{scale}_e = \max\big(1.4826\cdot \text{MAD}_A(s_e),\; 1.349\cdot \text{IQR}_A(s_e),\; 10^{-6}\big), \quad z_{ec} = \operatorname{clip}\!\left(\frac{s_{ec} - \operatorname{med}_A(s_e)}{\text{scale}_e},\; -3,\; 3\right)$$
4. **`FLARE v1/v2` 同向与距离一致性门控**：
   $$a_c = \mathbb{I}[\text{avail}_c] \cdot \mathbb{I}[z_{1c}\cdot z_{2c} > 0] \cdot \max\!\left(0,\; 1 - \frac{|z_{1c} - z_{2c}|}{3}\right)$$
   - `S12` 共识分：$c_c = 0.50\, z_{1c} + 0.50\, z_{2c}$
   - `S13` 预注册固定共识分：$c_c = 0.40\, z_{\text{FR},c} + 0.30\, z_{1c} + 0.30\, z_{2c}$（仅当 `FR` 缺失时退回 `0.50/0.50`）
5. **仅在正一致集合上零和居中（禁止全集再居中）**：若 $\sum_{c \in A} a_c \le 10^{-9}$ 直接返回原顺序 $C$；否则：
   $$\mu = \frac{\sum_{c \in A} a_c c_c}{\sum_{c \in A} a_c}, \quad d_c = a_c (c_c - \mu), \quad H_c = \frac{d_c}{\max(1,\; \max_{k \in A}|d_k|)} \in [-1, 1]$$
6. **底座分数有界化（连续分优先，单调秩先验兜底）**：
   - 若窗口 $A$ 内存在连续融合分 $b_c$ 且尺度 $> 10^{-8}$：$B_c = \operatorname{clip}\!\left(\frac{b_c - \operatorname{med}_A(b)}{3\,\text{scale}_b}, -1, 1\right)$
   - 否则用有界单调秩先验：$u_c = -\ln(1 + p_0(c)),\quad B_c = \frac{2(u_c - \min_A u)}{\max_A u - \min_A u} - 1 \in [-1, 1]$
7. **硬位移封顶（`<= 2` 位）+ 权重自动折半回退**：
   - 依次尝试 $\alpha \in \{0.15, 0.075, 0.0375, 0.0\}$，计算 $t_c = (1 - \alpha) B_c + \alpha H_c$ 并按 `(-t_c, p0(c))` 归并排序窗口 $A$；
   - 取首个满足 $\max_{c \in A} |\text{rank}_{\text{new}}(c) - p_0(c)| \le 2$ 的 $\alpha$；
   - 输出 $P_{\text{final}} = [C_1] + \text{sorted}(A) + [C_{11 \dots n}]$，并硬断言：**Rank 1 逐字节不变、Rank 11–25 逐字节不变、候选集多重集合哈希严格一致、最大位移 `<= 2`**。

---

## 四、未来 9 天总规划（Dec 5 – Dec 14 冲金牌保底 -> 冲 Top-10）

| 日期 / 阶段 | 核心战役与目标 | 硬准入门控 |
| :--- | :--- | :--- |
| **Day 0（今日 12/05 Wave-7）** | 1. **`S12`（Slot #1/5）**：`S2-v2 (0.524)` + 有界 `FLARE-v1/v2` 残差 (`Ranks 2–10`)<br>2. **`S13`（Slot #2/5）**：公开榜首 `mizero/v214 (0.522)` + 有界 `FRNet+FLARE-v1/v2` 残差 (`Ranks 2–10`)<br>3. 构建并冻结本地真基准 **`HardIso-timsTOF-500+`**（`max_Tanimoto ∈ [0.55, 0.65]` + 高密峰 `>=150` 切片 + 独立 OOF MS2 底座代理 + 复现 `0.42/0.48` 反事实扣分）<br>4. 按评估推进 **`S14`（无文档流行度纯 MS2 对冲保险：`S1-v2 0.523` + `FLARE-v1/v2`）**；保留 `S15–S16` 只给严格过门版本 | `rank1_changed == 0`, `tail_changed == 0`, `max_disp <= 2`, exact candidate set preserved; `HardIso` 冻结哈希 |
| **Day 1–2（12/06–12/07）** | 汇总 `S12/S13/S14` 实测 LB；基于基线连续分 margin + `HardIso` OOF 检验**受控脆弱 Rank-1 解锁**（仅当基线连续 margin 处于底部且多家族强共识时微幅解锁） | 化合物/骨架分组 OOF 配对 Bootstrap CI > 0 且 Rank-1 误翻率严格受控 |
| **Day 3–4（12/08–12/09）** | **#1 训练主攻：`FLARE-v2-Large` Hard-Negative Listwise 微调** —— 25 候选列表（`±5 ppm`、~70% 同式、Tanimoto `0.55–0.70` 硬近异构体 + 高密峰增强 + Listwise CE Loss） | `HardIso-timsTOF-500+` 与 `Cohort B timsTOF` 双正且显著提升 |
| **Day 5（12/10）** | **#2 训练主攻：`DreaMS-v4` Hard-Negative Listwise 微调**（从 `v4` 起步，绝不从 `v5`；保留 `v3` 作独立集成成员） | 独立正交增量 `ΔMRR > 0` 且对 `FLARE-v2-HN` 形成真正互补 |
| **Day 6（12/11）** | **#3 正交扩展：`MARASON-lite` Phase 0 严格 `Arm U` 门控**（仅未知分子+未知骨架 `ΔMRR >= +0.008` 且双域正才转 MVP；T4 紧凑索引采用 `int32` micro-Da 峰精度） | 未过 `Arm U` 硬门控即果断止损，不硬塞上线 |
| **Day 7–8（12/12–12/14）** | **终榜收口封版**：冻结最强 **1 发 Overall（目标 `0.538–0.548+`） + 1 发无文档流行度纯 MS2 对冲**；全流程隔离沙盒与重排哈希回归测试；`2026-12-14` 前零未验证改动 | 双保险稳锁私榜，严防公榜抖动与流行度洗牌 |
