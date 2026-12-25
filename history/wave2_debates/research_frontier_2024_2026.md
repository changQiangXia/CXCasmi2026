# CASMI Research Frontier 2024–2026

Scope: primary conference/journal pages only. Preprints or non-archival claims
are not used as final evidence. The goal is to map current research to S41/S42,
not to replace the validated Kaggle frontier.

## Evidence matrix

| Work | Venue / evidence | Primary finding | CASMI implication |
| --- | --- | --- | --- |
| DreaMS | Nature Biotechnology 44, 630–640 (2026), open access | Self-supervised masked-peak + retention-order pretraining on millions of spectra gives reusable structural representations; 201M-spectrum Atlas | S39's DreaMS direction is scientifically sound; frozen SSL embeddings are useful but fine-tuning remains necessary |
| MassSpecGym | NeurIPS 2024 Datasets & Benchmarks, spotlight | Standardizes de novo generation, molecule retrieval and spectrum simulation with a generalization-demanding split | Use retrieval/generation/simulation metrics separately; do not judge one task by another |
| MIST reusability | Nature Machine Intelligence 6, 1296–1302 (2024) | Reproduced MIST and found some algorithmic complexity did not materially improve retrieval | Prefer simple, auditable S42 ranker components over complexity without drop-test |
| JESTR | Bioinformatics 41(7), btaf354 (2025) | Joint spectrum-molecule embedding; candidate regularization improved rank@1 by 5.72% across datasets | Train directly on candidate sets; candidate-aware regularization is aligned with S42 |
| DiffMS | ICML 2025, PMLR 267 | Formula-restricted graph diffusion; transformer encoder uses peak formulae and neutral losses; fingerprint-structure pretraining handles scarcity | Formula/neutral-loss physics branch and fingerprint-structure pretraining are relevant; de novo generation is future work |
| MARASON | ICML 2025, PMLR 267 | Neural graph matching improves retrieval-augmented spectrum simulation from 19% to 27% top-1 | Analog retrieval should compare candidate and analog by graph matching, not fingerprint alone |
| MSGo | Nature Machine Intelligence 7, 1879–1887 (2025) | Trained only on virtual spectra; probability-oriented masking; 48% validation structures | Virtual spectra are a viable future pretraining source; not a final-window replacement |
| DeepMet | Nature (DOI 10.1038/s41586-025-09969-x) | Language-model-prioritized candidate generation + MS/MS search; multi-source meta-learning raised annotation accuracy from 60% to 70% | A small meta-ranker over complementary evidence is supported |
| FIDDLE | Nature Communications 16, 11102 (2025) | Formula prediction with contrastive/auxiliary losses; formula-constrained reranking; strong on large molecules | Formula prediction/constraints are a first-class feature, not preprocessing only |
| Denoising Search | Nature Methods 22, 1008–1016 (2025) | Chemical/electronic denoising improved low-concentration identifications and doubled annotations in plasma | S43 should test spectral denoising before embeddings |
| RankNovo | ICML 2025, PMLR 267 | Listwise reranking of candidate sequences with explicit peptide/residual mass deviations | S42 should model candidate mass deviation explicitly; listwise candidate context is justified |
| Objective mismatch | NeurIPS 2026, primary poster | Fingerprint-similarity objectives can conflict with downstream retrieval; candidate-set structure changes the mismatch | Do not optimize only fingerprint accuracy; evaluate MRR@25 directly |
| Separability is not alignability | NeurIPS 2026, primary poster | Frozen encoders can separate identities without yielding a useful retrieval metric; candidate objectives can exploit decoy priors; simulated spectra beat frozen geometry | Fine-tuning/physics and candidate-aware objectives matter more than aligning two frozen embeddings |
| MSAlign | NeurIPS 2026, primary poster | Lightweight frozen DreaMS + MolDeBERTa alignment is strong; score fusion gives further gain; splits trade leakage against domain shift | Multi-model score fusion remains relevant; split design is a first-class research object |
| MolSpecFlow | NeurIPS 2026, primary poster | Modality-incomplete pretraining across spectra, molecules and fingerprints with mass/formula regularization | Long-term direction: pretrain with unpaired molecules/spectra; not current endgame scope |
| GLMR | AAAI 2026, 40(2):1561–1569 | Contrastive top-candidate prior followed by generative structure refinement and molecular-similarity reranking; >40% top-1 improvement on MassSpecGym/MassRET-20k | Hybrid candidate-then-generate is stronger than pure embedding alignment; future S44 direction |

Primary links:

- https://www.nature.com/articles/s41587-025-02663-3
- https://neurips.cc/virtual/2024/poster/97823
- https://www.nature.com/articles/s42256-024-00909-4
- https://europepmc.org/article/PMC/12233093
- https://proceedings.mlr.press/v267/bohde25a.html
- https://proceedings.mlr.press/v267/wang25dg.html
- https://www.nature.com/articles/s42256-025-01140-5
- https://www.nature.com/articles/s41586-025-09969-x
- https://www.nature.com/articles/s41467-025-66060-9
- https://www.nature.com/articles/s41592-025-02646-x
- https://proceedings.mlr.press/v267/qiu25i.html
- https://neurips.cc/virtual/2026/loc/paris/poster/151639
- https://neurips.cc/virtual/2026/loc/paris/poster/174022
- https://neurips.cc/virtual/2026/loc/paris/poster/155366
- https://neurips.cc/virtual/2026/loc/sydney/poster/149866
- https://ojs.aaai.org/index.php/AAAI/article/view/37132

## What is directly actionable

### A. S42 ranker: retrieval objective and explicit mass residuals

NeurIPS 2026 objective mismatch + RankNovo + JESTR all point to the same
principle: optimize the candidate retrieval objective, not an auxiliary
fingerprint metric. S42 already uses LambdaRank over candidates. Add:

- absolute precursor-mass error and candidate mass deviation;
- S38/S39 rank disagreement and top-margin;
- MetFrag/physics residual evidence;
- candidate-aware regularization/hard negatives.

Gate: paired Fold-1 MRR `+0.003`; no Rank-1 regression.

JESTR implementation detail: candidate regularization is enabled only in the
last ~3% of contrastive epochs, mixed at weight `0.1`, before a separate
candidate-pair classifier. This supports a two-stage S42 design:

1. learn general spectrum/candidate representations on normal pairs;
2. finish with hard candidate/listwise calibration near the end.

MSAlign's full paper makes the same point more strongly: a mass/formula-defined
candidate set already provides natural hard negatives, so expensive generic hard
negative mining is less useful than candidate-based InfoNCE. Its lightweight
adapters over frozen DreaMS/MolDeBERTa and late score fusion are directly
aligned with our listwise candidate reranker.

Controlled CASMI ablation: adding explicit score-to-leader margins and
mass-percentile features to a ranker that already had within-molecule z/rank
changed KEEP1 MRR from `0.642104` to `0.642097` (no gain). Stop this redundant
feature arm; direct retrieval objectives remain useful, but extra handcrafted
context is not automatically additive.

### B. S43 preprocessing: spectral denoising

Denoising Search shows noise ions can dominate low-abundance spectra. Before
changing model architecture, add a CPU/GPU preprocessing arm:

- electronic-noise removal using repeated intensity thresholds;
- low-abundance chemical-noise suppression;
- compare current peak selection vs denoised spectra under S38/S39.

Gate: timsTOF/NP slice gain `+0.003`; no loss of top-1 library hits.

CASMI smoke result: using retained intensity after candidate-conditioned
denoising as a standalone candidate score was negative on 20 P0 molecules
(`0.6217 -> 0.6023` KEEP1 MRR, one extra Rank-1 loss). The package remains a
candidate for input-quality features only, not direct ranking.

### C. S44 structural graph matching for analog evidence

MARASON shows that graph matching between retrieved analogs and candidate
structures is better than naive retrieval augmentation. A future branch may:

- retrieve top structural analogs for each query;
- compute candidate-to-analog graph affinity;
- add this as a physics/structural feature to the S42 ranker.

This is promising but higher implementation cost than S42/S43.

### C2. Candidate-prior + generative refinement (future)

AAAI 2026 GLMR first retrieves candidate molecules, then conditions a generative
model on the spectrum and candidates, and finally reranks by molecular
similarity. This is a stronger architecture than direct frozen-embedding
alignment, but it requires a new generator and cannot be safely introduced in
the current endgame.

### D. Not in current endgame

- de novo SMILES generation (MSGo, DiffMS);
- modality-incomplete pretraining (MolSpecFlow);
- full DreaMS alignment from scratch (MSAlign);
- external NIST-derived training or test probing.

These require new training pipelines and independent validation and are not
compatible with the remaining submission budget.

## Main conclusion

The current S38/S39/S41/S42 direction is aligned with the 2024–2026 frontier:

- DreaMS supports spectrum SSL and fine-tuning.
- MassSpecGym supports separate retrieval/generation/simulation evaluation.
- JESTR and RankNovo support candidate-aware listwise training.
- NeurIPS 2026 theory warns against optimizing fingerprint similarity instead
  of retrieval.
- Denoising Search and DiffMS support explicit spectral/formula preprocessing.

The largest implementable next levers are:

1. direct candidate retrieval/listwise objective with mass-residual features;
2. denoising only as an input-quality feature after a positive OOF ablation;
3. graph-matched analog evidence;
4. domain-shift-aware splits between leakage and unseen chemical space.
