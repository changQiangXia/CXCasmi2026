# #11 Solution Note: ShunkiKyoya (Solo) — `Public #4,528 → Private #11 (0.448)`

- **Final Rank**: **#11 (Solo Gold)** | **Public LB**: `0.427` (**Rank `#4,528`**) → **Private LB**: **`0.448`** (**跃升 `+4,517` 名！！**)
- **Writeup Title**: *11th Place Solution (Public 4528th → Private 11th)*
- **Original Link**: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/11th-place-solution-public-4528th-private-11th
- **Open-Source Repo**: https://github.com/ShunkiKyoyaP0/casmi2026_11th_solution
- **Trained Weights**: https://www.kaggle.com/datasets/shunkikyoya/casmi26-11th-place-models (`~2.59 GB`)
- **Raw Copy**: [`../raw/rank11_11th-place-solution-public-4528th-private-11th.md`](../raw/rank11_11th-place-solution-public-4528th-private-11th.md)

## 核心打法：彻底零启发式 + 自训合成谱 FPNet + 人类–LLM 交替简化循环

1. **基于领域 SOTA 的反公榜定力**：
   - 赛前研读主办方论文并估算：不依赖文献引用数等元数据启发式时，~`0.40` 的纯谱图模型就足以争夺金牌，因此早在公榜一路飙破 `0.53+` 时就断定公榜严重过拟合，坚决禁止任何对未知分子不可用的流行度/文献数特征。
2. **四大核心模型升级（将公开 FPNet 本地 250 NP Class-2 CV 从 `~0.25` 狂拉至 `~0.63`）**：
   - 取消基于频率的指纹位筛选；
   - 新增 **Set Transformer** 聚合同一分子的多张质谱图；
   - 使用**自行重训版 GLACIER 生成的合成谱图**扩增训练集；
   - 改进相似度打分公式（由 LLM 提出并经多化学域本地 CV 验证）。
3. **对抗 LLM 复杂度膨胀的双阶段 Prompt 循环**：
   - 针对 AI Agent 爱堆补丁、叠逻辑的通病，作者在全程保持"零启发式 + 多域验证"约束下，严格交替运行两步指令：**（1）提升本地 CV →（2）在不掉点的前提下彻底简化方案**。
   - 终局冲刺期借助 Astra 6.3 将 Private LB 从 `0.405` 一举推高至 **`0.448`**（`+0.043`）。

## 震撼启示
- **公榜第 4,528 名（`0.427`）→ 私榜第 11 名金牌（`0.448`，倒挂上涨 `+0.021`！）**：这是全赛事最极端的"反流行度红利"实证——只要完全剥离公共脚本的 125 分子过拟合与流行度捷径，一个干净、靠合成谱训练的端到端多谱指纹模型+简洁集成就能横扫 4,500+ 支公共栈队伍。
