<!-- rank: 3 | team: Camaro | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/3rd-place-solution -->
# 3rd place solution

Thanks to Enveda and Kaggle for a great competition. The 12-place jump from Public to Private came from validation, not model count: we built a leak-free CV and a strict experimental protocol, then trusted both when the Public LB disagreed.

## 1. Validation and methodology

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1554318%2F64aa5218b8738c57b61f29b30842b314%2F01_validation_framework.png?generation=1797335118165557&alt=media)

Naive CV breaks in CASMI26 for three reasons: structures leak through upstream models, the data shifts from Orbitrap/QTOF to a 100% timsTOF test set, and the Public LB has only ~127 molecules. We dealt with all three before scaling up models.

1. **Strict 2D-structure isolation.** We removed every overlapping 14-character InChIKey and stereochemistry-stripped tautomer from all upstream models, so the ~10k molecules used to train the downstream rankers got true out-of-fold scores. We also dropped metadata that gives away the instrument (peak count, spectrum count, instrument flags).
2. **Three-class composite CV.** We combined two external holdouts (~1,960 molecules) with simulated Class 2 (in DB without reference spectra) and Class 3 (novel structure) timsTOF tests, built by removing the ground-truth reference spectra or DB entries. A Class 1 (known reference) guardrail ensured known molecules never regressed.
3. **Pre-registered gates and leak audits.** Every change had to hold up under 100-fold nested scaffold CV and beat a within-molecule feature-shuffle control. A late audit found 80 molecules with a subtle isotope leak. Once we removed them, the gain from a pretrained fingerprint model turned out to be a false positive, and we dropped that model.

## 2. Why trusting CV and methodology paid off

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1554318%2Ff7e59fd5fad8c2a054a1e97948b29088%2F02_cv_vs_private.png?generation=1797335136908222&alt=media)

Our main downstream rankers use pairwise structural-similarity attention between candidate molecules. We upgraded the candidate-pair edge features from **32 channels** (Morgan fingerprint similarity) to **80 channels** (multi-bandwidth RBF kernels over Morgan, AtomPair, and TopologicalTorsion similarities, trained with RankNet loss):

| Configuration | Pair features | Local CV | Public | Private | Outcome |
|---|---|---:|---:|---:|---|
| 32ch ensemble (3 model variants, 90 models) | 32ch Morgan | 0.5957 | 0.560 | 0.472 | Selected (Final 1) |
| **70% 32ch + 30% 80ch hybrid (135 models)** | 32 + 80ch | 0.5986 | 0.559 | **0.473** | **Selected (Final 2), #3** |
| 50% 32ch + 50% 80ch hybrid | 32 + 80ch | ~0.6020 | 0.555 | 0.477 | +0.005 |
| 100% 80ch (4+ runs, incl. 6-layer) | 80ch Multi-FP | 0.6001–0.6038 | 0.549–0.554 | 0.479 | Best CV and Private (+0.007) |
| 32ch + neutral-loss reference penalty only | 32ch Morgan | 0.5991 | 0.557 | 0.462 | Rejected (−0.010) |
| 32ch + per-spectrum top-2 + reference penalty | 32ch Morgan | 0.6017 | 0.547 | 0.460 | Rejected (−0.012) |

Private deltas are relative to Final 1 (`0.472`).

**Trusting CV.** As we raised the 80ch weight `0% → 30% → 50% → 100%`, Private went up at every step, `0.472 → 0.473 → 0.477 → 0.479`, while Public went down (`0.560 → 0.549`).

**Trusting methodology.** A leak-free CV alone is not enough, because validation molecules drawn from public libraries are still biased toward well-known compounds. For example, adding PubChem literature and patent counts jumped local CV by `+0.035`, because well-studied compounds dominate public libraries while obscure natural products on test do not. We rejected shortcuts that exploit "how well-known a molecule is" on principle. The same discipline ruled out two late-stage post-processing overlays (`+0.005` on CV, `0.547` combined / `0.557` penalty-only on Public): a hard neutral-loss threshold against Orbitrap/QTOF references depends on instrument-specific behavior rather than generalizable spectral matching, and keeping even the penalty alone would have cost `−0.010` on Private (`0.462`, 6th place).

## 3. Five-stage pipeline (< 7h on Kaggle 2×T4)

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1554318%2F3b229f13f65afcb127ed4aca86425d66%2Fsolution_images_03_pipeline_overview.png?generation=1797335155859736&alt=media)

1. **Calibration and candidate search (~870 candidates per molecule).** We applied a `+1e` (`+0.00054858 Da`) m/z correction to positive-mode timsTOF queries (`+0.003–0.004` LB). Molecular formulas come from an XGBoost predictor (`95.2%` top-1) with an out-of-distribution fallback gate. Candidates come from a reference + COCONUT database (`712k` structures), a multi-signal cascade search over PubChem `106M` (`+0.007` LB), and fragment cleave-and-recombine generators for novel structures, narrowed by a fingerprint filter.
2. **Six complementary scorers, all leak-free.** Reference/analog spectral matching, ICEBERG, GLACIER, a 9-model GrAFF-MS ensemble, a custom retrieval-augmented MS2 predictor (inspired by MARASON, conditioned on the top-3 nearest reference spectra), and custom fragment-to-peak cross-attention matchers.
3. **Three-branch set ranking with pairwise attention.** We blended base set rankers (`35%`), an analog and one-step structural edit branch (`15%`), and our pairwise similarity attention branch (`50%`) using the 32ch / 80ch edge features above. All `135` models run in one pass over a shared 80ch similarity table. A Class 1 guard routes molecules with a reference match through a conservative baseline.
4. **Score-frozen Class 3 candidates (+20) and top-25 re-ranking.** We freeze all original candidate scores bit for bit (`max|d| = 0.0`) and score only 20 newly generated fragment-join candidates (`+0.0022` CV, `0.000` LB drop). The top 25 are then re-ranked by nine high-resolution (256-peak) fragment-to-peak cross-attention models (general models plus hard-negative isomer duels) together with the retrieval-augmented MS2 predictor.
5. **Output and QA.** Predictions are deduplicated by 14-character InChIKey. Every release passed MD5 verification after re-download, corrupted-SMILES stress tests, a CPU parity check (`< 1e-15`), and a dry run on Kaggle 2×T4.

## 4. What our gates rejected

- 12 publicly shared pretrained neural scorers: no gain on 307 strictly unseen molecules (`−0.0013` to `+0.0006`). We judged them overfit to MassBank/GNPS overlap.
- Four extra fingerprint prediction models: redundant with our 256-peak fragment-to-peak matchers. Their gains vanished once the 80 isotope-leak molecules were removed.
- Isomer difference-peak training (4.83M real pairs) and a false-reference classifier: near-random (`0.38–0.57`) on shared hard failures.
- More than 20 novel Class 3 join candidates: the extra false positives cancelled the extra recall.

Happy to answer any questions:)