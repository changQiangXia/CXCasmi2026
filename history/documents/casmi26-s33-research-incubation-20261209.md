# CASMI26 `S33` 研究孵化、五牌证伪、`S30a=0.510` 复盘与 `S33b-Pure0531-AdaptiveR1` 封版报告

> 日期：`2026-12-09 02:50 CST`  
> 状态：**全部本地科研、工程封版、全量 E2E 压测与 `cdx(max)` 独立对抗 `GO` 终审已完成；严格遵守“commit 需要用户审批”铁律，全程 0 次未授权 Kaggle 上传/推送/提交，今日提交配额 `4/5` 完好未动用。**  
> 冻结尺子校验：`CV42_MANIFEST` (`7e2c71d1...21d08fa4a`) 与 `CV50_SLATES` (`1ed49096...7b733b86`) 100% 未改动。

---

## 一、五张大牌诚实证伪总账（对照绿灯 `S32-L0-R2ONLY`）

| 牌号 | 路线与实现 | 独立基准实测 | 增量对照 `S32-L0-R2ONLY` | 结论 |
|---|---|---|---|---|
| **牌 1** | `L1` PC-tail Top-26..100 捞鱼 | `np246` 仅 `+0.00067`（纯尾部） / `+0.00114`（提升） | 远低于 `+0.0040` 硬门槛 | **淘汰 / 延期** |
| **牌 2** | **`S33-AdaptiveR1`（冻结 `S32` 上的三大家族一致校准自适应 Rank-1）** | **5/5 全局 Murcko OOF `73W/1L (98.65%)`；`cb +0.02083 (5W/0L)`；`np246_base_fp25 0.50838 → 0.53277 (+0.02439, 12W/0L=100%)`；`np246_d2_05dnx 0.52964 → 0.55606 (+0.02642, 14W/1L)`** | **`W1 P1 +0.01812` (`+0.03447` vs `0.531`)、`cb +0.02083`（三基线 VETO 全 PASS）、`np246 +0.02439..+0.02642`** | **核心上船（`S33b` 主推）** |
| **牌 3** | `S33-CrossIso-v2`（9.4M FP16，6 通道精确质量峰↔原子交叉注意力 + 中性丢失定位，双零泄漏 12k 步） | 验证集同分异构体 `0.88054 vs 0.22145`，`W1 np1500=0.793 / hard=0.601`，T4 `36.8s` | 紧骨架 `np246` 单模坍塌至 `0.18789`；叠加 `S32` 后 `W1 dP1=+0.00001`、`np246=-0.00013`、`CV5.0=-0.00173` | **证伪不上船** |
| **牌 4** | 四重物理约束 21 规则（14 正 + 7 逆）生物合成图编辑器 + 真实 `BT-4` 母体 | 盲测 118 对 Class-3b **`45.76% (54/118)` vs 打乱 `0%`**；`np246` 缺失池挽回 `3/35`（含真 Class-3b）；`CV5.0` 缺失挽回 `16/240 (6.67%)` 跨 6 类酶反应 | 端到端神经打分 MRR：`CV5.0 +0.00304`（0 伤害），但 `np246` 仅 `+0.00033 (< +0.0030` 门禁) | **保留为诊断/影子模式，不改实盘** |
| **牌 5** | 跨分子式 4 项物理惩罚 | `comb_dMRR = -0.00072` (`14W/28L`)，`np246 -0.00206` | 负收益 | **直接淘汰** |

---

## 二、重大实盘破案：`S30a (59538645) = 0.510` vs `S28b (59508016) = 0.531`

### 1. 实盘析因铁证
| 提交编号 | 代号 | 核心改动 | Kaggle Public LB | 相对 `S28b` |
|---|---|---|---:|---:|
| `59508016` | **`S28b`** | 原封不动 `0.531` `Outer[7]` + 纯下游 `D6 (2×S20)` | **`0.531`** | **`+0.000`** |
| `59508012` | `S28a` | `Frozen[34]` `B1` (`w_d2=0.50`) | `0.510` | `-0.021` |
| `59509579` | `S28ab` | 与 `S28b` 仅差 `Outer[7]` (`Frozen[34]` `B1`) | `0.510` | `-0.021` |
| `59511412` | `S29a` | `B1 + D6 + A1` | `0.510` | `-0.021` |
| `59511447` | `S29b` | `B2 (B1+DNX) + D6 + A1` | `0.510` | `-0.021` |
| **`59538645`** | **`S30a`** | **已修复 2-subproc 无 CUDA-before-fork 的 `B2` + `fallback_to_stock_pc` + `D6` + `A1`** | **`0.510`** | **`-0.021`** |

### 2. 本地复测与 `cdx(max)` 联合定案
详见 [`cdx_s30a_autopsy_s33b_reply.md`](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s33_research/cdx_s30a_autopsy_s33b_reply.md)：
1. **排除工程管道 Bug**：`S30a` 无隐藏 `IS_RERUN=True` 管道故障；本地 25 分子耗时 `S28b (104.22s)` vs `S30a (104.01s)` 持平，全量 400 分子 `pc_runner_cpu` 仅 `26.9 分钟` 远低于 `2.5h` 超时。
2. **根因定性（上游 `B1/B2` 分布漂移破坏硬阈值门控）**：
   - 25 分子 `input/test.parquet`（全套真实 `CASMI_POP_*` 环境变量）实测：
     - 原版 `STOCK (S28b)`：`raw_fz` 中位数 **`+571.4`**，`best_pool_fz` 中位数 **`+684.0`**，`rel = raw_fz - best_pool_fz` 中位数 **`-113.1`**（最大 `+285.0`）。
     - `B1 (w_d2=0.50, scale=0.6536)`：`raw_fz` 中位数暴跌至 **`+418.3` (`-153.1`)**，`best_pool_fz` 反升至 **`+710.0` (`+26.0`)**，`rel` 中位数掉至 **`-151.2` (`-38.1`)**。
     - `B2 (+Frozen[40] DNX)`：`raw_fz` 进一步掉至 **`+397.6` (`-173.8`)**，且 **40% (`10/25`)** 的 PubChem Rank-1 换人（全量 400 分子 `DNX` 改写 `71/400` Rank-1 与全部 `400` 份 Top-25）。
   - `Frozen[43]` 的硬阈值提拔规则（`REL_TH=600`、`cand_rel > 150`、`S_TAU=6`、`pop >= 5`，原笔记实测价值 `+0.024..+0.037` Public LB）是围绕原版 `z_prod` 分布校准的；上游注入 `B1/B2` 直接触发了跨 5 次提交的固定 **`0.510 (-0.021)`** 墙。
3. **关键风控截获**：此前封装的 `S33a`（`casmi26-s33-adaptive-r1.ipynb`）仍继承了 `S31a/S32` 的 `B2` `Outer[7]`！得益于在提交审批前及时核对 `S30a=0.510` 并联手 `cdx(max)` 深度复盘，我们直接构造了完全剔除上游 `B1/B2` 的 **`S33b-Pure0531-AdaptiveR1`**。

---

## 三、`S33-AdaptiveR1` 零泄漏签名审计核心指标

签名审计文件：[`s33_adaptive_r1_signed_audit.json`](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s33_research/s33_adaptive_r1_signed_audit.json)（`audit_sha256 = d5679bd01c2c43089770703e376723c690c2f992b9a9d9e893c9f60efc87d9d2`）  
锁定参数：`tau_same=1.50`, `tau_cross=2.00`, `gamma=0.00`, `eta=0.00`, `lib_max_cap=0.85`（严格有限值守卫：`None/NaN/±inf/>=0.85` 一律否决）, `require_all_4p=True (4/4)`, `require_all_xphys=True (4/4)`, `require_dd=True (2/2)`, `require_bt4=True`，旧 Rank-1 强制保底至 Rank-2（单题最大回撤封顶 `-0.50` RR），全局熔断器 `rank1_changed > max(25, floor(0.25 * n_scored))` 触发全量退回精确 `S32`。

| 评估世界 / 面板 | 基座说明 | `S32-L0-R2ONLY` | `S33-AdaptiveR1` | 净增益 / 胜负比 | 零泄漏 & 稳定性校验 |
|---|---|---:|---:|---|---|
| **World 1 全局嵌套 Murcko OOF (`W1-noCB`)** | 原版 `0.531` 底座 | — | — | **`73W / 1L (98.65%)`**（同式 `65W/1L`、跨式 `8W/0L`） | **0 / 4,000** 跨面板 Murcko 泄漏；**5/5 折**独立选中 `(1.50, 2.00)` |
| **World 1 全量 (`P1 / P2`)** | 原版 `0.531` 底座 | `P1 +0.01638` | **`P1 +0.03447 / P2 +0.03588`** | **`+0.01812` vs `S32`** | `hard +0.02000 (20W/0L)`、`np1500 +0.01744 (53W/1L)`、`tof2k 0.0` |
| **外部真实 ICE/GL `cb (n=120)`** | 原版 `0.531` 底座 | — | **`+0.02083` vs `S32`** | **`5W / 0L (100.0%)`** | 对 `0531 / S31a / S32` **三线 VETO 全 PASS**；`cb_zero (n=96)` `+0.02604 (5W/0L)`；双清洗模型 `5W/0L` |
| **外部实测植物 NP `np246_base_fp25`（精确匹配 `S33b` 原版 `0.531` 池，无 `B2`！）** | **原版 `0.531` `Frozen[34]` 池** | `0.50838` | **`0.53277`** | **`+0.02439` (`12W / 0L = 100.0%`, `p=1.0000`)** | `95% CI [+0.01240, +0.03719]`；零 W1 骨架 `n=188`: **`+0.02394 (9W/0L = 100.0%)`**；双清洗模型 `12W/0L` |
| 外部实测植物 NP `np246_d2_05dnx`（仅参考 `S33a` `B2` 池） | `B2` 池 | `0.52964` | `0.55606` | `+0.02642` (`14W / 1L`) | 零 W1 骨架 `10W/0L`（但线上 `B2` 存在实盘 `-0.021` 风险） |
| **World 3 `CV5.0`** | 生产口径对齐 | — | `0 flips / 0 harm` | 3 独立家族 `{S22, DD, BT-4}` 结构检验 **`+0.01914 (43W/1L=97.7%)`** vs 打乱 `+0.00684` | 5/5 Murcko 折全正 |

---

## 四、候选对比：`S33b-Pure0531-AdaptiveR1`（主推）vs `S33a-B2-AdaptiveR1`（留档）

| 维度 | **`S33b-Pure0531-AdaptiveR1`（主推首选）** | `S33a-B2-AdaptiveR1`（不推荐首发） |
|---|---|---|
| **Notebook 路径** | [`casmi26-s33b-pure0531-adaptive-r1.ipynb`](file:///root/autodl-tmp/enveda-casmi-2026/notebooks/submission/candidate-s33b-pure0531-adaptive-r1/casmi26-s33b-pure0531-adaptive-r1.ipynb) | [`casmi26-s33-adaptive-r1.ipynb`](file:///root/autodl-tmp/enveda-casmi-2026/notebooks/submission/candidate-s33-adaptive-r1/casmi26-s33-adaptive-r1.ipynb) |
| **体积 / 990KB 限制** | **`975,721 B`**（余量 **`14,279 B`**） | `983,576 B`（余量 `6,424 B`） |
| **Notebook SHA-256** | `4187bb9d61e3d3dc2c3be98a57877d53043b1e1187d78aad834420f0cab497a5` | `745dd87f9a83518a8cbcee9d676500aa1a74a7e88859141113323bcb4be011cf` |
| **共享私密数据集** | [`casmi26-s33-meta/`](file:///root/autodl-tmp/enveda-casmi-2026/notebooks/submission/candidate-s33-adaptive-r1/casmi26-s33-meta)（精确 8 文件、0 `.pyc`） | 同左（精确 8 文件、0 `.pyc`） |
| **`Outer[7]` 上游底座** | **100% 逐字节等于实盘 `0.531` `S28b`**（原版 `4.0h` `pc_runner.py`，零 `B1/B2`，零 `Frozen[40]` DNX） | 继承 `S31a/S32` 的 `B2` 上游（与实盘 `5/5 = 0.510` 墙同源） |
| **`Outer[37]` `D2+DNX`** | **纯下游独立推理**：直接读 `/kaggle/working/effective_query_spectra.parquet`，5 项 SHA 强钉死（含内存原始字节 `exec(compile)` 防 `.pyc` 投毒），`casmi`/`sys.path` 零污染，400 分子仅 **`5.49s`**（显存净增量 `0.02 MB`），12 分子与缓存版 `max_abs_diff = 0.0` | 读取上游 `pc_d2_logits.npz` / `pc_d2_emb.npz` |
| **`Outer[42..44]`** | **100% 逐字节与 `S33a` 一致**（`4×XPhys + 4PX OVF` + `S33-AdaptiveR1` + `V66AG Proof`） | 已通过 14/14 故障注入 + 400×25 E2E 压测 |
| **本地全量 E2E 压测** | [`s33b_e2e_report.json`](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s33_stress_test/s33b_e2e_report.json)：**5/5 套件 + 11/11 故障注入全部 PASS** | [`s33_e2e_report.json`](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s33_stress_test/s33_e2e_report.json)：4/4 套件 + 14/14 全部 PASS |
| **`cdx(max)` 独立终审** | [**`Binding Verdict: GO`**（0 阻塞缺陷）](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s33_research/cdx_s33b_final_signoff_reply.md) | [Round-3 `GO`（受限于 `B2` 0.510 墙，不建议优先推）](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s33_research/cdx_s33_signoff_v3_reply.md) |

---

## 五、待用户审批后的标准执行命令（当前尚未执行任何一条）

> **注意**：以下命令均需等待用户明确回复批准后方可执行；第 1–2 步为**零配额消耗**的私密数据集上传 + 非计分 T4 smoke commit；第 3 步计分提交仅在 T4 smoke 回执全绿并获再次确认后执行。

```bash
# Step 1（需审批）：私密上传 8 文件零字节码数据集 intoxicatinglips/casmi26-s33-meta（不耗提交配额）
KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)" \
  /root/autodl-tmp/enveda-casmi-2026/.mamba-kaggle/bin/kaggle datasets create \
  -p /root/autodl-tmp/enveda-casmi-2026/notebooks/submission/candidate-s33-adaptive-r1/casmi26-s33-meta \
  -r zip

# Step 2（需审批）：推送主推候选 S33b-Pure0531-AdaptiveR1 做非计分 T4 12-mol Smoke Commit（不耗提交配额）
KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)" \
  /root/autodl-tmp/enveda-casmi-2026/.mamba-kaggle/bin/kaggle kernels push \
  -p /root/autodl-tmp/enveda-casmi-2026/notebooks/submission/candidate-s33b-pure0531-adaptive-r1
```
