# #1 Solution Note: MarvinTMB (Carson Burke) — `0.509 Private`

- **Final Rank**: **#1 (Gold)** | **Private LB**: **`0.509`** | **Public LB Rank**: `#2,452` (跃升 `+2,451` 名！)
- **Writeup Title**: *1st Place: Principled Engineering Is All You Need*
- **Original Link**: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/1st-place-principled-engineering-is-all-you-need
- **Open-Source Repo**: https://github.com/CarsonBurke/casmi
- **Raw Copy**: [`../raw/rank01_1st-place-principled-engineering-is-all-you-need.md`](../raw/rank01_1st-place-principled-engineering-is-all-you-need.md)

## 核心打法与工程哲学

1. **彻底拒绝公共脚本与硬编码启发式规则**：
   - 洞察公共高分 Notebook（`0.531/0.532` 系）是在 ~125 个公榜分子上堆叠数百条微调的过拟合产物（终榜全线跌至 `#500` 以下 `0.377` 及更低，落后 #1 整整 `0.132`）。
   - **明确零使用（全部封杀）**：
     - 无 library-cosine shields（库余弦护盾）
     - 无 rank-1 locks / swap margins（Rank-1 锁定与换位阈值）
     - 无 ppm-based reordering（基于 ppm 的重排）
     - 无 training-set membership rules（训练集成员规则）
     - 无 NP-likeness overrides（天然产物相似度覆盖）
     - 无 popularity term at ranking time（排序期流行度项）
2. **第一性原理拆解信息瓶颈**：
   - 怀疑标准现成工具（GLACIER、ICEBERG、FPNet 等）会限制上限，转而针对每一处信息损失构建定制化模型与 5 引擎物理框架，并包含 de novo 生成分支（其获胜提交为 `v13`）。
   - 自我反思的待改进点（极具参考价值）：LightGBM 排序器仅看标量特征导致信息损失（已转向端到端 Neural Ranker）、跨 5 个物理引擎做 z-scoring 过于粗糙、de novo 仅取 Top-1 分子式、早期离线评测存在训练/验证意外共享导致对 NP 预测力不足。
3. **AI Agent 时代的新型竞赛工作流**：
   - 全程**零手写代码**，由 Gemini Neon（作者盛赞其在写 Kernel 与优化训练/推理管道上比 Opus/Fable 综合快 **10×**）与 Opus/Fable 执行，人类专注认识论（epistemics）、瓶颈诊断与原则把关。
   - **反文档幻觉原则**：发现 Agent 极易轻信文档/注释而偷懒不看源码导致自我叙事幻觉，后期直接删光除评测账本外的全部文档与注释，强迫 Agent 直接读代码下结论。
   - **原则高于单一离线指标**：宁可接受逻辑自洽但离线略低的方案，也绝不接受逻辑支离破碎但离线虚高的补丁。

## 对我方的核心启示
- 我们后期围绕 `0.532` 公共脚本打造的 `KEEP1` / `lib_shield` / `R1 margin` / `MT8` 几乎逐条踩中了 #1 列出的 6 条"绝不触碰清单"——虽带来了稳健的 Public `+0.005` (`0.537`) 与 Private `+0.012` (`0.382` vs `0.370`)，却也彻底锁死了突破 `0.45+` 的天花板。
- 相反，我们最接近 #1 哲学的早期独立管道 `S21 v2`（`0.508 Pub → 0.403 Priv`）恰恰拿到了我方全周期最高私榜！
