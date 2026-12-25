# #8 Solution Note: DrHB (Solo GM) — `0.453 Private`

- **Final Rank**: **#8 (Solo Gold — 成就 Kaggle Grandmaster!)** | **Private LB**: **`0.453`** (`Public 0.506`)
- **Writeup Title**: *8th Place Solution: I Became a Kaggle Grandmaster. Thank You.*
- **Original Link**: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/8th-place-solution-i-became-a-kaggle-grandmaster
- **Open-Source Repo**: https://github.com/DrHB/casmi26-8th-place-solution | 论文与权重：[PathDAG](https://github.com/DrHB/PathDAG) / [ARBITER-MS](https://github.com/DrHB/ARBITER-MS)
- **Raw Copy**: [`../raw/rank08_8th-place-solution-i-became-a-kaggle-grandmaster.md`](../raw/rank08_8th-place-solution-i-became-a-kaggle-grandmaster.md)

## 核心架构：91M 化学预训练生成器 + `PathDAG/PathFlow` 物理裂解 DAG + `SpecSet` 轴向精排

1. **7 面板严格防泄漏验证（4,449 查询，4-fold 双重分组）**：
   - 同时按 **Murcko 骨架** 与 **规范互变异构体连通性** 分组；3 主面板（已知谱 `0.9288` / 库内无谱 `0.6874` / 库外新分子 `0.2692`）+ 4 压力面板（类药、timsTOF NP、误导库匹配、大分子未知 NP）。
   - 完全无视 Public LB 做决策（凭本地 CV 拒掉了 `0.508 Public` 激进门控版——该版 Private 暴跌至 `0.441`，而选中的 `0.506` 保守版冲到 **`0.453`**！）。
2. **四阶段管道（单张 T4 `7h 33m` 全程跑完）**：
   - **纯化学预训练（9,100 万分子）**：先在无谱图的 91M 结构上预训练紧凑分子生成器（从分子式、精确质量、指纹重建 SMILES），再用配对谱图微调生成库外候选。
   - **`PathDAG` + `PathFlow`（核心物理正向模拟器）**：
     - 键感知图 Transformer 编码分子 → 构造裂解有向无环图（DAG）→ 碎片态间消息传递并回看原分子原子 → **用同式异构体做负例训练**；
     - `PathFlow` 在 DAG 上做马尔可夫转移概率传播，**多条汇合裂解路径（如先断 A 后断 B 与先断 B 后断 A 得到同一碎片）在 log 空间合并叠加**而非重复发射峰！
   - **`SpecSet`（候选 × 峰 二维轴向 Transformer 联合精排）**：
     - 在完整候选列表的模拟谱图 `(Candidate × Peak)` 网格上双向做轴向注意力（候选题内跨峰 + 同一峰位跨候选直接对比异构体差异峰！）；
     - **显式建模"预测有峰但实测无峰"惩罚（predicted-but-unobserved peaks）**！
   - **保守终局门控**：仅在检索库证据弱时才允许生成候选晋升 Rank-1。

## Private LB 实证阶梯消融（极高参考价值）
- 纯嵌入打分：`0.323`
- 正向模拟 `PathDAG`：`0.365` (`+0.042`)
- `+ SpecSet` 轴向联合精排与融合：**`0.442` (`+0.077` 核弹级跃升！)**
- `+` 保守生成晋升门控：**`0.453` (`+0.011`)**
