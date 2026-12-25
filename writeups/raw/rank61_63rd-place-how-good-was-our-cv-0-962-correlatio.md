<!-- rank: 61 | team: Mater Tow | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/63rd-place-how-good-was-our-cv-0-962-correlatio -->
# 63rd place | How good was our CV? 0.962 correlation with private scores

My AI agents and I got serious about CASMI in the last two weeks. I was greedy for gold and wanted to see how far we could get.

We started with local validation and leaderboard probes. We submitted the top three guesses from [jiyuhao1213’s v214](https://www.kaggle.com/code/jiyuhao1213/casmi26-v214) one at a time. The first guess alone scored **0.480 on public**, so we were reluctant to change it. On private it scored **0.295**.

We iterated on [sanpier’s notebook](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap) using **790 molecules from nine sources**. We combined source-level CV on 476 with a blinded run on 314 more. Each molecule contributed its reciprocal rank, with zero for a miss.

Across **16 variants**, Spearman’s rank correlation with private MRR was **+0.962 for local CV** and **−0.572 for public MRR**. Local CV picked the same top three as private, with the first two reversed.

Local, public and private MRR for 16 variants ordered by local CV. Deep6 led locally at 0.474, J and A tied on public at 0.540, and H led on private at 0.418.

- **FC → FCP** restored discarded candidates, bringing 99 correct answers into the local top 25 and pushing 7 out.
- **J → A** required V10 and V14 to agree before changing the first pick. Public stayed at 0.540. Private rose from 0.386 to 0.394.
- **C5P → H** let [PhysBreak V14](https://www.kaggle.com/datasets/zjzdgrzh/casmi26-physbreak-isomer-v1) move one candidate to first while keeping the rest in order. That fixed 42 first picks locally and lost 6. Public fell by 0.015. Private rose by 0.016.

Deep6 beat H by 0.005 locally. H beat Deep6 by 0.007 on private. We let H’s public score talk us out of our best entry.

We chose Deep6 and F5P, climbing from 165th to **63rd** with **0.411**.

[Evaluation dataset](https://www.kaggle.com/datasets/tanakaai24/casmi26-local-cv-790) · [Scoring notebook](https://www.kaggle.com/code/tanakaai24/casmi26-local-cv-and-private-scores) · [RDKit wheel for SMILES scoring](https://www.kaggle.com/datasets/metric/rdkit-2026-3-3-wheel)