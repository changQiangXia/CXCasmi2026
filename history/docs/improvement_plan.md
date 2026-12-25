# Improvement Plan - Enveda CASMI 2026

## 1. Diagnosis

The task is candidate retrieval plus ranking, not free-form generation from
scratch. A system must first retrieve the correct connectivity into a
25-candidate list, then distinguish same-formula isomers. The score is
dominated by:

- Class 1: direct spectrum-to-library matching.
- Class 2: retrieval from chemical databases when the answer has no public
  spectrum.
- Class 3: generated or derivative candidates that are genuinely absent from
  the candidate database.

Primary metric:

- Full-list MRR@25 against the exact official canonicalization.
- Coverage: whether the truth appears anywhere in the 25 candidates.
- Conditional reciprocal rank: rank quality given coverage.
- Same-formula isomer-panel MRR: sensitivity analysis for re-rankers.

Validation cohorts:

- 250 `enveda-np-examples` molecules from timsTOF natural-product chemistry.
- About 600 structure-disjoint natural-product structures present in
  COCONUT/PubChem but not in the reference library used for that query.
- About 400 structure-disjoint natural products outside COCONUT to approximate
  novelty.
- All reference spectra for a held-out structure are removed across every
  source library.
- Public pretrained-model evaluations exclude structures present in the
  model's training corpus, especially MassSpecGym.
- The public leaderboard has about 125 molecules and is confirmation only.

Decision rule:

- Local full-list MRR is the primary decision metric.
- Accept a change only when it improves MRR by at least 0.01 on at least two
  validation cohorts, the paired structure-bootstrap 95% CI excludes zero,
  and coverage does not fall by more than 0.005.
- Learned models require at least three seeds or a seed ensemble.
- Public-leaderboard changes below 0.01 are treated as undecided.

## 2. Analogous evidence

- `open-problems-single-cell-perturbations`: weak input and many targets make
  validation and target-level prioritization the main lever.
- `neurips-open-polymer-prediction-2025`: chemistry labels and pretrained
  models require external-data overlap checks; randomized SMILES augmentation
  and robust calibration can help, but corruption-driven public gains do not
  imply the same private behavior.
- `kaggle-llm-science-exam`: retrieval quality sets the ceiling; re-ranking
  cannot recover an answer absent from the candidate set.
- CASMI public discussions: direct spectral retrieval nearly solves Class 1;
  the residual errors concentrate in same-formula isomers; simulated novel
  classes are systematically too easy.

## 3. Candidate improvements

| # | Hypothesis | Mechanism | Evidence | Falsification test | Expected gain | Cost | Risk | Kill criterion |
|---|---|---|---|---|---|---|---|---|
| 1 | Fix metric and structure-disjoint validation | Prevents sibling spectra and identity overlap from inflating CV | Official metric; discussion 762779 shows 0.75 leaky CV falling to 0.109 LB | Reproduce official metric doctests and assert zero self-match in holdout | Enables all decisions | 2 h | Low | Any metric mismatch or a held-out identity left in the reference library |
| 2 | Reproduce a frozen 0.517 public retrieval base and instrument every channel | Establishes a strong candidate-recall floor before model changes | Public 0.517 notebooks use library search, analog propagation, FPNet, ICE/GL | Run unchanged on visible set and local cohorts; record per-channel coverage and rank contribution | Baseline near public 0.51 | 3-4 h | Public-code overfit | Hidden-run notebook fails or local per-class diagnostics cannot be reproduced |
| 3 | Entropy-weighted direct library search plus exact metric-key deduplication | Exact and near-exact spectra dominate Class 1 | EDA reports MRR about 0.907 on natural products with reference spectra | A/B against cosine-only and raw InChIKey dedup on full candidate lists | Large Class 1 gain | 3 h | Instrument/adduct shift | Class 1 full-list MRR below 0.85 or dedup removes true alternatives |
| 4 | Analog propagation and in-silico fragmentation for same-formula groups | Correct molecules are often one substructure edit from a spectral neighbor; parsimonious fragment explanations separate isomers | Public pipelines report strong Class 2 gains; community ablations improve isomer-panel MRR substantially | Hold candidate pool fixed; toggle analog score or MetFrag-lite score only | +0.02 to +0.05 Class 2 MRR | 5-8 h | Novelty simulation optimism | Full-list MRR gain < 0.005 or two cohorts regress |
| 5 | Fold-safe spectrum-to-fingerprint scoring and a small ranker ensemble | Fingerprint likelihood ranks database structures by structural plausibility independent of library presence | FPNet and fingerprint f.z channels recur across public 0.5+ systems | Compare one model, seed ensemble, and hybrid on MassSpecGym-disjoint cohorts | +0.01 to +0.03 | 8-16 h | Pretrained overlap and seed variance | No gain on MassSpecGym-disjoint data or seed ensemble removes the gain |
| 6 | Forward-MS/MS isomer fusion, gated to same-formula groups | Predicted fragment spectra add connectivity evidence that fingerprint similarity cannot provide | Latest public step from 0.511 to 0.514 comes from ICEBERG/GLACIER on top-25 same-formula isomers | Re-rank only same-formula groups; compare with and without forward scores on fixed candidates | +0.003 to +0.01 | 4-8 h | Runtime and model bias | No gain on isomer panel or runtime exceeds the 9 h budget |
| 7 | Conservative virtual-natural-product and Class-3 tail hedge | Novel answers can only score if a generated derivative is present; tail slots are cheap when top ranks are protected | Public virtual tiers and priors often gain around 0.001-0.004; community reports weak true novel transfer | Allow candidates only after rank 2; compare coverage and MRR on the absent-from-Coconut cohort | +0.001 to +0.01 | 4-8 h | Decoy dilution and public overfit | Top-1 accuracy falls, or generated candidates do not raise novel coverage |

### Incubated label-free candidates

Two candidates are frozen and ready for review but have not been submitted:

- **C1 gap-gated VT heads:** starts from the exact 0.517 output and only swaps
  Rank-1 with an existing Rank-2 VT challenge when it leads by at least `1.5`
  calibrated z, has parent evidence of at least `0.10`, and is not opposed by
  two-engine top-3 consensus. Candidate-specific engine ranks replace the
  invalid molecule-level `library_max` shield.
- **C2 component-level unique Rank-1:** restricts Hungarian assignment to
  processed molecules and exact Rank-1 collision components, using only the
  current top two identities. Placeholder rows never enter the assignment.

Both retain their complete source candidate sets. On the 12-molecule Kaggle
smoke fixture, C1 performs one bounded Rank-1/Rank-2 swap without changing
visible MRR or coverage, while C2 reports zero processed Rank-1 collisions.
On the 250-molecule NP panel, C2's single real collision component produces
zero measured MRR change. Design and kill criteria are in
`/root/autodl-tmp/documents/casmi26-candidate-incubation.md`.

### First evidence-backed trick: preserve five pre-VT identities

The strongest public 0.517 wrapper restores a four-candidate retrieval prefix after
virtual natural-product expansion. A newer paired study evaluated five retained
identities on 413 held-out molecules:

- Enveda scaffold holdout: 93 molecules, +0.01157 MRR@25.
- CASMI 2022: 297 molecules, +0.00974.
- MassSpecGym 1.5: 23 molecules, +0.03557.
- Combined: +0.01159, from 0.41251 to 0.42410.
- Scaffold-bootstrap 95% CI: +0.00666 to +0.01743.
- It improved 22 molecules and lowered 2.

The implementation change is deliberately narrow: replace
`vt_tail_restore(..., cutoff=4)` with `vt_head_preserve(..., cutoff=5)`.
The first five identities come from the pre-virtual-expansion retrieval list,
and the remaining slots keep the original full-pipeline order after metric-key
deduplication. This is experiment `T001` in the local experiment tracker.

## 4. Execution order

### 2026-12-03 - foundation

- Complete environment and data download.
- Pin RDKit 2026.03.3.
- Implement and test official MRR@25.
- Generate InChIKey14-disjoint and Murcko-scaffold-disjoint folds.
- Define fixed local cohorts and experiment ledger.

### 2026-12-04 - retrieval baseline

- Build a streaming spectral library from training data.
- Implement neutral mass, adduct handling, spectrum cleaning, entropy
  similarity, and structure-level aggregation.
- Establish direct-library baseline and measure Class 1 coverage.
- Create the first valid submission artifact for format debugging only.

### 2026-12-05 - Class 2 candidate generation

- Add COCONUT/PubChem-permitted candidate pools.
- Add mass-shifted analog propagation.
- Train a LightGBM LambdaRank baseline with rank, similarity, mass, formula,
  adduct, and structural-neighbor features.
- Submit the best locally validated retrieval/ranker baseline.

### 2026-12-06 - isomer-focused modeling

- Add MetFrag-lite or equivalent parsimonious fragmentation scoring.
- Build the same-formula isomer panel.
- Evaluate fragment features only inside top same-formula candidate groups.
- Keep direct library winners protected when their similarity is strong.

### 2026-12-07 - entry/team deadline and checkpoint

- Verify competition entry is active.
- Freeze the strongest reproducible base.
- Record submission count, local metrics, runtime, and exact dependencies.

### 2026-12-08 to 2026-12-09 - strong single models

- Add or reproduce a permitted spectrum-to-fingerprint model.
- Compare single seed, multi-seed mean, and rank fusion.
- Evaluate ICEBERG/GLACIER evidence on MassSpecGym-disjoint cohorts.
- Keep only channels that improve full-list MRR, not only an isomer panel.

### 2026-12-10 to 2026-12-11 - ensembling and novelty hedge

- Fuse independent channels with fixed, locally selected weights.
- Add a conservative Class-3 tail after the top database candidates.
- Check coverage separately from conditional rank.
- Run at least two public A/B submissions only for changes expected to exceed
  the leaderboard noise floor.

### 2026-12-12 - freeze and select

- Freeze feature generation and model checkpoints.
- Produce two final candidates: the highest expected private score and a
  more conservative hedge.
- Reject any change supported only by the public leaderboard.

### 2026-12-13 - Kaggle rerun validation

- Attach every external artifact to the notebook.
- Disable internet and run from a clean Kaggle session.
- Validate `submission.csv`: exact molecule IDs, 1-25 guesses each, no nulls,
  metric-key deduplication, and runtime below 9 hours.
- Retrieve logs and artifact manifests.

### 2026-12-14 - final submission

- Select the two final submissions.
- Confirm both are complete and scored.
- Record final public score, selected notebooks, runtime, and rollback path.

## 5. Risks and compliance

- Never use visible molecule IDs as answers.
- Never use NIST or models derived from NIST.
- Keep only clearly permitted public external data and checkpoints.
- Do not use unfiltered PubChem without a strong within-formula ranker.
- Do not trust public pretrained-model gains without excluding their training
  structures.
- Do not optimize class weights to a guessed class mix.
- Do not spend final submissions on unvalidated public-only improvements.

## 6. Definition of done

- Official metric tests pass with RDKit 2026.03.3.
- A clean hidden-test-safe Kaggle notebook produces a valid 400-row
  submission within 9 hours.
- At least two final submissions are complete.
- Leaderboard status and score are retrieved and recorded.
