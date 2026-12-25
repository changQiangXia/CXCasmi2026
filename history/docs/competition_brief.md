# Enveda CASMI 2026 Competition Brief

## Task

Predict a ranked list of up to 25 two-dimensional chemical structures, encoded
as SMILES, for each molecule from LC-MS/MS spectra. A molecule can have 1-16
spectra at different collision energies or adducts. Predictions are made per
`molecule_id`, so evidence from all spectra must be aggregated.

## Metric

The official metric is MRR@25:

```text
MRR@25 = mean(1 / rank_of_first_correct_guess)
```

Only the first correct guess counts. Matching:

1. Parse the predicted and answer SMILES with RDKit 2026.03.3.
2. Remove stereochemistry.
3. Apply RDKit tautomer canonicalization.
4. Convert to InChIKey and compare the first 14 characters.

Submissions contain `molecule_id,smiles`; candidate SMILES are joined with
semicolons in descending preference.

## Data

`train.parquet`:

- 2,539,608 spectra.
- 275,810 unique InChIKey14 structures.
- 51,291 molecular formulas.
- 11 source libraries.
- 18 columns.
- The dominant source is `enveda-180` with 1,153,785 spectra.
- `enveda-np-examples` is the closest domain match: 1,184 spectra, about 250
  common natural products acquired on the same timsTOF pipeline.

`test.parquet`:

- 1,213 spectra, 400 molecules in the downloadable placeholder.
- The real hidden rerun is about 1,500 spectra and 400 molecules.
- 1-16 spectra per molecule, median 3.
- Monoisotopic mass 157-1,159 Da, median 348 Da.
- Ten possible adducts and both ionization modes.
- All hidden-test spectra use timsTOF.

The visible test is not a useful holdout. All 1,213 visible spectra match
training records from `enveda-180`, and all 400 molecule identities can be
recovered from those records. The leaderboard reruns the notebook on a hidden
file.

The hidden test contains three novelty classes:

- Class 1: the structure has public reference spectra.
- Class 2: the structure is in PubChem or COCONUT but has no public spectra.
- Class 3: the structure is novel and absent from PubChem.

The class proportions are hidden. Community estimates disagree materially.

## Evaluation constraints

- Featured code competition.
- Notebook-only submissions.
- Internet disabled during rerun.
- CPU or GPU notebook runtime must be at most 9 hours.
- Five submissions per day.
- Up to two final submissions.
- Final submission deadline: 2026-12-14 23:59 UTC.
- Entry and team-merger deadline: 2026-12-07 23:59 UTC.
- Maximum team size: five.

## External data and compliance

- Public external data is allowed when it is open and reasonably accessible.
- CC-BY-NC sources were explicitly allowed by the host.
- Publicly released checkpoints are allowed when their training code and
  training data are available and satisfy the same rules.
- PubChem, COCONUT, ChEBI, LIPID MAPS, MassSpecGym, GNPS, MassBank, MoNA,
  DreaMS, GLACIER, ICEBERG, and CFM-ID 4 have been identified as permitted.
- NIST data, derivatives, and models trained on NIST are prohibited.

## Public score landscape

Snapshot on 2026-12-03:

- Approximately 6,552 teams.
- Leader around 0.573.
- Gold boundary around 0.529 at the time of the selected public notebook
  analysis.
- Strong public notebooks around 0.509-0.517.
- Early clean retrieval baselines around 0.31-0.34.

Verified through the Kaggle kernel-score API on 2026-12-03:

- `dennis6886/casmi26-parent-spectrum-reranking`: 0.517.
- `kozykappa/casmi26-0-517-nlc-overlay-ice-gl`: 0.513.
- `dfenglei/casmi26-p520-fork`: 0.503 despite "p520" in its title.
- `josepedrosolano/casmi26-p518ag`: 0.496 despite "p518" in its title.

Notebook titles and claimed targets are therefore not reliable substitutes for
the kernel's scored result.

The strongest public systems are retrieval and re-ranking pipelines:

1. Entropy-weighted direct spectral-library search.
2. Neutral mass calculation from the precursor and adduct.
3. Mass-shifted analog propagation across neighboring spectra.
4. Candidate pools from training structures, COCONUT, filtered PubChem, or
   virtual natural-product derivatives.
5. Learned spectrum-to-fingerprint models.
6. In-silico fragmentation and forward MS/MS models such as ICEBERG and
   GLACIER to separate same-formula isomers.
7. Rank fusion, adduct/natural-product priors, and structural deduplication.

## Key empirical findings

- Class 1 is close to solved by direct spectral similarity.
- Most remaining errors are same-formula constitutional isomer errors.
- Mass-window width is not the main lever once the correct formula is known.
- Label-free in-silico fragmentation is useful, especially within small
  same-formula isomer panels.
- Public pretrained models can appear stronger on holdouts containing their
  training structures. Evaluation must exclude known training overlap.
- Unfiltered PubChem expansion can harm ranking by introducing decoys.
- Reported Class 3 gains have shown weak leaderboard transfer.
- Public leaderboard noise is large: about 125 scored molecules, and a
  no-effect variant can show roughly +0.005 to +0.01 by chance.

## Sources

- Competition overview and data:
  https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
- Official metric notebook:
  https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank
- External-data clarification:
  https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330
- Allowed datasets and models:
  https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748270
- Validation strategy:
  https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748524
- Identity-disjoint CV and LB noise:
  https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/762779
- MRR lessons and isomer focus:
  https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254
