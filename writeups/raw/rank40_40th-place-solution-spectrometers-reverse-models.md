<!-- rank: 40 | team: Deniz Özaydın | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/40th-place-solution-spectrometers-reverse-models -->
## TL;DR

- **Task:** given one MS/MS spectrum of an unknown molecule, return a ranked list of candidate structures (up to 25 per spectrum).
- **Our pipeline in brief:**
  1. Pull candidates from big structure databases inside the precursor-mass window.
  2. Pin a library match when it is very close.
  3. Re-rank the rest with **our digital spectrometers**, networks that draw the spectrum a candidate would give, compared with the measured one.
  4. Re-rank also with **reverse models** that read the spectrum into a fingerprint.
  5. Re-rank with a 15-model stack.
  6. Our **look-again model** reads the spectrum a second time with the finalists in view; its score is one term of the Stage-2 law.
- **Best private score:** own-v16-k92-la-v11p2, **.442** private / .482 public. That entry is our .507 base plus the look-again model as one added term. On the private leaderboard it would have placed 16th.
- **Score of record:** our two final picks scored .383 and .418 private. Our team placed **40th** of 7,275 with **.418** on the private leaderboard (top score .509).
- **Main lesson:** the public board misled us. Our highest public entry (.547) scored .383 private. All five of our last-day entries beat the base on the private board.

## Final results

| Entry | What it is | Public | Private |
|---|---|---|---|
| **own-v16-k92-la-v11p2 v1** (12-14) | base .507 + look-again two-pass V1_11 as a Stage-2 term, weight 1 | .482 | **.442** (our best) |
| own-v16-k92-prefix-e160-ns v1 (12-12) | base + three last stages run verbatim from evgendvorkin's public V55 notebook | .502 | .439 |
| own-v16-k92-lp v1 (12-01) | base + our formula-blind reader as a Stage-2 scorer | .500 | .438 |
| own-v16-k92-l16p9b v1 (12-14) | base with a 16-layer, 9-pass spectrometer (L16P9) | .474 | .429 |
| own-v16-k92-la-f2b20kf-r2 v1 (12-14) | base + look-again F2b (an earlier checkpoint) | .475 | .422 |
| **own-v16-k92 v1** (11-23), FINAL PICK | the base: own-v16 with the library pin raised .90 -> .92 | .507 | .418 |
| **pubx-k4a-ours-a2 v1** (12-13), FINAL PICK | sanpier's public notebook (.531) + a reader pick at rank 3 (K4) + our Stage-2 law on ranks 4-25 | **.547** (our best public) | .383 |

We made 151 entries in all. The competition was Featured, with 50,000 USD in prizes and 7,275 teams.

![Figure 1](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F19343144%2F485bbc6455dd7654a1ac99224f14cd3b%2Ffig2_key_entries.png?generation=1797612908036556&alt=media)

*Figure 1. Our key entries, public score (light) against the final private score (dark).*

![Figure 2](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F19343144%2F31efca114dfcc1c9bb276963b87809c8%2Ffig1_public_vs_private.png?generation=1797612940103045&alt=media)

*Figure 2. All 151 entries. Our own pipeline (blue) held up on the private board; the 17 entries built on public notebooks (orange) scored highest in public and fell the most.*

## The problem as we framed it

Every test spectrum falls in one of three cases. These are our working labels, not the host's:
- **Class 1:** a reference spectrum of the same molecule exists in an open library. A close library match is usually right.
- **Class 2:** the structure is in a structure database (PubChem, COCONUT) but has no reference spectrum. The answer must be ranked among thousands of same-mass candidates. Most of the score is won or lost here.
- **Class 3:** the structure is in no database. It must be proposed (edited or written) and still ranked.

The board metric is "CASMI: Mean Average Precision". With one correct structure per spectrum, the average precision of a ranked list is 1 / (rank of the correct structure), so the board score equals MRR at 25, the measure our offline tests use on our own held-out panels.

## Data, licences and traceability

Rule facts we worked under:
- DreaMS is allowed.
- Permissively licensed MassSpecGym models are fair game.
- The test is what a model's weights were trained on; NIST, METLIN and vendor libraries are banned.
- The host (David Healey, about 11-23): a pretrained model must be traceable back to its training data.

**Data our best entry's models use**:
- **The competition training set:** 2,539,608 spectra from 11 libraries (enveda-180, enveda-np-examples, pluskal_ms2, RIKEN, GNPS, MassBank, MoNA, Spectraverse, MS-DIAL, drug_plus, Masaryk).
- **Our structure database:** db_kaggle, 92,877,240 rows, built from PubChem (public domain) + COCONUT (CC0) + the training structures.
- **A second PubChem pool:** 89,281,079 rows, our own build from the PubChem FTP.
- **COCONUT:** CC0.
- **Spectra our spectrometer drew:** for COCONUT molecules (the synthetic training data of the reverse models).

**Our own audit** of every trained weight file in our kernels (11-25): no kernel loads DreaMS, an LLM or Hugging Face weights, and nothing found touches NIST, METLIN or a vendor library.

## The pipeline of our best entry, stage by stage

Kernel: deniz143wow/own-v16-k92-la-v11p2 (private; 19 datasets; GPU, no internet). Kaggle 2x T4, wall budget 8.7 h.

![Figure 3](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F19343144%2F2c827aaf7e70d51d8dc61e4010fba2da%2Ffig3_pipeline.png?generation=1797612973263243&alt=media)

*Figure 3. The stages of our best entry, own-v16-k92-la-v11p2.*

**Lineage**:
1. P3 (.477) = v5 + reverse weight 1.5.
2. P8 (.492) = + our natural-product fine-tuned reverse model in the final re-rank.
3. own-v8-v6k-c3w2 (.500) = P8 + TP1, TUREV edits (39 operations, SpecEditNet), the KAPI gate and a COCONUT prior.
4. own-v16-t4x2-superstack (.501) = our two-GPU build on that .500 body + our 15-model stack.
5. own-v16-k92 (.507) = library pin .90 -> .92.
6. own-v16-k92-la-f2b20kf-r2 = + look-again F2b.
7. **own-v16-k92-la-v11p2** = the look-again checkpoint swapped to the two-pass V1_11.

**Stage 1, candidates**:
- **Lane A:** PubChem candidates in the precursor-mass window, scored by our fingerprint rankers (R063_all, R042_all) and three small forward MLPs (trained on the competition set only).
- **Lane B:** the ±10 ppm windows of db_kaggle, scored by our second spectrometer S3 (1,995,222 spectra, 10 libraries) and the R6 fingerprint ensemble (real + 30 % synthetic spectra).

**Stage 1b, top-200 pick**: our ranking reverse model rev_syn80L. It maps a spectrum to a 4,348-bit fingerprint and was trained on the real training set plus 8.9 M spectra drawn by our spectrometer.

**Library pin**:
- A candidate whose library entropy similarity is at least **.92** is pinned to rank 1. Pinned molecules skip the later stages.
- Moving the pin from .90 to .92 was the whole change from .501 to .507. Bench on 250 molecules: +.016 [+.007, +.027] when the truth is not in the library; −.003 / −.005 (the interval includes 0) when it is.

**Stage 2, our law**:
- **Two spectrometers** (v1.2b and a 14.0 M-parameter twin) draw the top 200 candidates; the match is the mean square-root cosine.
- **The fine-tuned reverse model** FT_syn80RE adds +1.5 z.
- In the kernel the Stage-2 score is stage-1 score + 3 z(spectrometer) + 1.5 z(reverse), plus the look-again term below.

**Stack**: 15 models re-score the top 24: CrossRDA-v2 x7, CrossRDA-v3 x5, IonCompat x2, SpecGraphCLIP-XL.

**Class 3 and derivatives**:
- **TUREV** proposes small edits of top candidates: 39 hand-written edit operations plus two SpecEditNet edit models. A LightGBM gate (KAPI) decides whether an edit may enter ranks 1-3.
- **ONSEL** adds a COCONUT prior.
- **Generators:** two spectrum-to-SMILES generators (C3a, C3b; trained on real spectra plus synthetic COCONUT spectra) propose structures that are in no database.

**Look-again, a term inside Stage 2**:
- The two-pass V1_11 checkpoint (202,535,703 B) is added to the Stage-2 law at weight 1.
- The instrument field is forced blank.
- Its writer head is never run in this entry.

## The ideas behind it

- **The digital spectrometer.** If you can draw the spectrum a candidate would give, you can compare drawings with the measurement. This also lets you make training data for molecules that have no measured spectrum.
  - We trained our main spectrometers from scratch on the competition set plus eight open libraries: 266,801 molecules, the evaluation panels excluded, two passes.
  - We then used them to draw millions of spectra for COCONUT natural products.
- **Reverse models.** These read a spectrum into a fingerprint, and the database is then searched by agreement.
  - **The ranking reverse model:** trained on real plus drawn spectra (rev_syn80L), then fine-tuned on 622,776 real natural-product spectra (FT_syn80RE).
  - **The writing reverse model:** writes the molecule itself for class 3.
- **"Look-again."** One model trained on both jobs from the start:
  - It outputs a fingerprint.
  - A fixed algorithm scores every database row in the 10 ppm window (the 92.9 M-row table) and returns the top 32.
  - The same model then reads the spectrum again, with its own first guess and the 32 finalists in view.
  - It picks one, or says "not in the database" and writes the molecule.
  - The reader is 6 layers, width 512, 24.58 M weights; the "twice" form re-runs that same reader (49.46 M in all).

![Figure 4](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F19343144%2F6ffb94a5ce34275fa11b329cad020d59%2Ffig4_look_again.png?generation=1797612987807327&alt=media)

*Figure 4. The look-again model: one reader, used twice.*

- **Many views, one law.** The stage-1 rankers, two kinds of spectrometer, the reverse models and the 15-model stack each see the problem differently. A simple z-scored law combines them, and a library pin protects the easy cases.
- **The two-pass rule.** Training items are seen about twice, no more. Our stage-1 rankers R063_all / R042_all trained 8.1 passes on average, above it.
- **The simulator line.** A physics-based (quantum-chemistry) fragmentation simulator as an independent check. It did not reach the final kernel (see below).

## Training details

| Model | Size | Data | Training |
| --- | --- | --- | --- |
| Spectrometer v1.2b | 3.2 M | competition set + 8 libraries, 266,801 molecules | 2 passes, random init |
| Spectrometer 13M | 14.00 M | same | 35,631 steps, 2.0 passes, random init |
| Spectrometer S3 | not recorded | competition set + 10 libraries, 1,995,222 spectra | from scratch |
| rev_syn80L | not recorded | real + 8.9 M drawn spectra | 4,348-bit fingerprint output |
| FT_syn80RE | not recorded | rev_syn80L recipe, then 1 pass on 622,776 real spectra | fine-tune |
| Look-again V1_11 | 49.46 M (whole model) | real + drawn spectra | two passes |

**Hardware:** inference on Kaggle 2x T4; training on rented single-GPU machines.

## How the look-again model got to work

The first runs:
- **Its first look lagged the plain fingerprint control:** truth in the top 32 at .157 against .257 for the control at step 5,000 (control final .266).
- **Its second look did not read the spectrum:** it scored the same with the spectrum scrambled (MRR .053 vs .053).

The cause was measured: the choice, route and write losses pulled on the shared reader about 200 times harder than the fingerprint and lookup losses (.80 / .81 / .77 vs .003 / .004). The fix re-weighted the losses (fingerprint 10, lookup .1, choice .05, route .05, write .03; lookup temperature 8).

![Figure 5](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F19343144%2F8e615950a982c90b982b0296d2003b39%2Ffig5_loss_balance.png?generation=1797612998478046&alt=media)

*Figure 5. Before the fix, the choice / route / write losses swamped the fingerprint and lookup losses on the shared reader.*

The two-pass V1_11 checkpoint as a Stage-2 term:
- **Against F2b on our natural-product panel NP1:** +.0095 [+.0007, +.0210] (10 better, 5 worse, 143 the same).
- **On the board:** .442 private against F2b's .422.

## What did not work (short)

- **Mixing into public notebooks.** .547 public became .383 private. The board's public half rewarded overfitting.
- **The writer (class 3) inside look-again.** The first writer was exact for 0 of 303 truly-outside molecules. After the V1_11 fix: 1 of 293 with two passes, 2 of 281 with one pass. Truth outside the 32 finalists stays out of reach.
- **The physics simulator** on 400 no-database molecules (710 Orbitrap recordings): .3494 against .4478 [.4255, .4699] for our spectrometer, and 32 recordings failed.
- **A class-3 generator inside the kernel (P15).** .491 / .489 / .489 against .492 for the kernel without it: no gain shown.
- **Bond-cut rare-fragment voting** missed its bar (9 of 114, bar 20 %). Its zero-training cut score was at chance (.484 / .360).
- **Natural-product fine-tunes of look-again.** A null: NP1 −.0021 [−.0105, +.0045].
- **Halving the spectrometer weight in the law (3 -> 1.5).** .511 -> .483 public. The private scores were .417 vs .418, the same.

## Reproducibility

Our best entry is the private kernel deniz143wow/own-v16-k92-la-v11p2. It reads 19 datasets that sit on our two Kaggle accounts (deniz143wow and seymenaltnel). Code and datasets are private for now.

## Acknowledgements

- **Public notebooks:** sanpier's public .531 notebook (the base of our .546 / .547 entries), and evgendvorkin's public V55 notebook (three of its stages, run verbatim, in the prefix-e160 entry).
- **Data:** PubChem and COCONUT (our best entry); LOTUS and NPAtlas in some of our other entries, NPAtlas through a third-party table that ships its build script.
- **The host,** for the data and the rules answers.

**Team:** Deniz and Seymen.