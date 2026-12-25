<!-- rank: 12 | team: deanodotdotdot | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/12th-place-solution-dreams-glacier-and-the-bitter -->
# Overview

Congratulations to all who participated and thank you to Enveda and Kaggle for hosting such a fun competition. Code and artifacts for my 12th place solution, including model weights, can be found here:

- **GitHub (code):** https://github.com/deanodotdotdot/casmi-2026
- **GitHub (model weights and data tables, 16.4 GB):** https://github.com/deanodotdotdot/casmi-2026/releases/tag/final-submission-inputs
- **Kaggle datasets (the same files, as the submission notebook read them):**
  - Model weights: https://www.kaggle.com/datasets/deanodotdotdot/mass-spec-ranker-day4-final
  - Pipeline code: https://www.kaggle.com/datasets/deanodotdotdot/mass-spec-pipeline-code-day4-final
  - Structure index: https://www.kaggle.com/datasets/deanodotdotdot/mass-spec-isomer-index
  - Reference spectra: https://www.kaggle.com/datasets/deanodotdotdot/mass-spec-reference-spectra
  - Analogue structures: https://www.kaggle.com/datasets/deanodotdotdot/mass-spec-analogue-structures
  - COCONUT obtainable table: https://www.kaggle.com/datasets/deanodotdotdot/mass-spec-coconut-obtainable

Instead of writing about the exact details of the solution, this writeup will focus on my process and the pipeline at a high level. AI was used to augment this post with descriptions of the pipeline and exact figures. 

# Approach

As a current software engineer (and once-upon-a-time chemistry graduate) who uses LLMs heavily, I entered this competition with a few strong opinions that shaped my approach. They are:

1. LLMs are excellent at writing/optimizing software, searching the chemistry literature, and designing/implementing/troubleshooting ML/DL systems.
2. LLM outputs should not be taken at face value. There is no substitute for deeply understanding a problem yourself and one must constantly guard against entropy, slop, and mistakes when using LLMs to create systems.
3. ["The Bitter Lesson"](http://www.incompleteideas.net/IncIdeas/BitterLesson.html) is real.
4. The whole point of this competition is to improve spectra -> structure predictions. Even if a solution does not win, it's much more fun and worthwhile to try and build something that can generalize for unseen molecules.

Applying these opinions to the competition:

1. Agents wrote 100% of the code and I manually reviewed close to 0% of it. It's simply a waste of time to be manually coding and reviewing when agents can do it faster and more correctly if given the right environment. Same goes for ML/DL design and even generating experiment ideas.
2. The majority of my time was spent iterating on what the "right environment" for agents actually was. Coding and ML/DL best practices are certainly part of this, but I also spent a lot of time thinking about how to structure the repo, guardrails, automated testing, and parallel workflows so agents stayed productive without overfitting or proposing dumb experiments.
3. I heavily favored using models that can improve with more data (Transformer based models such as DreaMS and GLACIER) and focused on adding data that was not already present in the model weights (fine tuning GLACIER to support multiple adducts) or adding chemistry based features/data (explicit -H2O/-2H2O water-loss channels for steroids and terpenoids).
4. I was very paranoid of the public leaderboard and overfitting to known molecules. I also felt that any features added into the pipeline should have some reason for existing that is grounded in physical reality. Things like "literature priors" seemed very unattractive to me.

# The Pipeline

In order to iterate as quickly as possible, I divided my prediction pipeline into discrete stages. Discrete stages enabled me to measure how many true answers survived each stage of the pipeline and also allowed agents to work on each of those stages in parallel. The pipeline can be visualized below:
![Mass Spectrometry Structure Prediction Pipeline](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F36448920%2F7cb1e848608d7da85273642e2afa7b35%2Fmass_spec_pipeline.png?generation=1797970091887542&alt=media)

**1. Spectra Cleaning:** Raw query spectra are cleaned once using the exact same rules applied to the reference library: removing peaks above `precursor m/z + 2 Da`, merging peaks within 20 ppm, dropping noise below 0.1% of the base peak, keeping at most 300 peaks, and normalizing intensities to the base peak.

**2. Formula Enumeration:** Using each spectrum's adduct label and precursor m/z (corrected for a measured timsTOF mass offset), this stage computes the neutral mass and enumerates every physically valid molecular formula within a ±15 ppm window. **Recall gate:** this sets the first ceiling by measuring what fraction of true molecular formulas fall inside the mass window.

**3. Formula Scoring:** Every enumerated formula that exists in the structure index is scored against the query's MS/MS peaks using a per-peak log-likelihood ratio. Intensity-weighted peaks matching a valid subformula earn credit based on their mass accuracy relative to the probability of a random peak matching by chance in that m/z region (estimated from the local density of the formula's possible fragments), while unexplained peaks and large precursor mass errors are penalized.

**4. Filtering & Isomer Lookup:** I convert each formula's score and isomer count into a posterior probability proportional to `n_isomers × exp(A × score)` (with `A` fitted on development folds, treating every known isomer as equally likely a priori) and drop formulas once the probability per structure falls below `1.4e-5` (capped at 100 formulas, or 250 above 500 Da). Every known structure under the surviving formulas is then retrieved from a pre-built index of 90.5M molecules. **Recall gate:** this measures both whether the true formula survived the posterior cutoff and whether the true structure exists in the 90.5M-molecule database.

**5A. Candidate Shortlisting:** Because a single query can retrieve tens of thousands of isomers, a fast first pass combines database and natural-product priors, the formula score, and a 4-model contrastive ranker to narrow candidates down to a **Top-100 shortlist**. **Recall gate:** I track Top-100 recall here to verify that this fast filter does not drop true answers before the heavier models see them.

**5B. Library Match & Ensemble Reranking:** The Top-100 shortlist is reranked by an extensive ensemble of models. See the appendix for model details. Given the choice of MRR as the competition metric, molecule ranking is the most critical and difficult step. Deciding between close isomers was particularly difficult. Candidates with strong multi-peak matches against the 2.24M-spectrum reference library are promoted directly to the top. **Recall gate:** this stage produces the known-database Top 25, where I measure Top-25 recall alongside the competition metric (MRR@25).

**6. Novel-Structure Generation (Post-Stage):** For queries without a strong library hit, this post-stage proposes novel compounds missing from the 90.5M-molecule index in two ways: making small chemical edits to known molecules with similar spectra, and checking 1.11M natural products for any structure that matches the query's exact mass after one of 277 common biological reactions. Rather than adding these generated structures to the main candidate pool (where they lack database priors and could crowd out known answers), I score them separately with the neural ensemble and splice in high-scoring winners by margin, while always protecting library hits and Rank 1.

# Evaluation

I spent a lot of time thinking about how to evaluate the pipeline in this competition. Most approaches boiled down to holding out several validation sets and measuring how the pipeline performed on them. I focused mainly on:

1. **Making the evals fast to run.** This is easy to achieve and even easier to verify with LLMs today. Faster evals lead to more experiments which (hopefully) lead to more improvements.
2. **Ensuring that the evals are representative of reality.** I tried a lot of things here like creating sets divided by molecule class, size, instrument, vendor etc. and there was no clear silver bullet. I don't have a great recommendation here other than be skeptical, detail oriented and willing to pivot when you learn something new. A great example of this can be seen in the chart below where I dropped the CASMI 2017 and 2022 local evals late in the competition because I realized they used Orbitrap/QTOF instruments but the competition data was mostly timsTOF!

Here is a chart showing how the pipeline scored on local datasets throughout the competition:
![Evaluation Datasets Progression](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F36448920%2Fffa7d2f4ea30db1720a6107e44bbdd0b%2Feval_datasets_progression.png?generation=1797970162083324&alt=media)

Concretely, I built four development datasets across folds 0–4—**Enveda natural products** (171 timsTOF molecules, closest to the hidden test), **TIMS Bench plant standards** (17), **Public natural products** (3,332), and **GNPS timsTOF stress** (8,033)—alongside two locked external checks (**CASMI 2022 transfer**, 468, and **CASMI 2017**, 164) that were initially walled off from training and tuning but eventually got integrated. To prevent data leakage, every dataset carried manifests so molecules could be scored with their own reference spectra hidden (`noref`/`nolib`) versus cross-instrument copies visible (`twins`), while isolating compounds a model had never trained on. To keep agents from cherry-picking metrics, every proposed change had to pass a single frozen, tamper-proof **judge** (`judge.py`) that computed molecule-by-molecule paired differences with 10,000-replicate bootstrap 95% confidence intervals before returning `KEEP`, `DROP`, or `INCONCLUSIVE`. Later in the competition, I built a local virtual-leaderboard simulator (boardsim_ac) that sampled 20 stratified 400-molecule boards from a pool of ~1,700 unseen timsTOF natural products. This included database molecules with metadata hidden and simulated novel compounds (created by deleting the true answer from the database) to test the full pipeline end-to-end.

# Selected Thoughts

Most questions about the pipeline are probably best answered by cloning the repo and asking agents. However I think there are a few interesting tidbits that may help out future chemists or Kagglers. Here they are in no particular order:

- Stages 4->5B were initially combined as one "ranking" stage but over the course of the competition they separated (mostly to help facilitate more experimentation). The very first iteration of ranking I tried was a modified version of [DreaMS](https://www.nature.com/articles/s41587-025-02663-3) with adduct and collision-energy embeddings. There were a few reasons for this: 1. Many smart researchers have approached the MS spectra -> structure problem before. It seemed to me to make a lot of sense to start from a strong foundation and build on top. 2. À la the Bitter Lesson, I believe a general model with enough data and compute will outperform very clever domain specific ones. 3. DreaMS is fast to run (using a fingerprint MLP let me score ~4M candidate structures across ~23 minutes on Kaggle CPU alone) and easy to score (ranking millions of candidates is just cosine similarity via a dot product, taking only a few seconds). This made it feasible to run a lot of experiments fast.

- The single largest MRR gain in the competition came from retraining the DreaMS ranker with simulated [GLACIER](https://arxiv.org/html/2606.29161v1) spectra (+0.084 MRR)! Using simulated data was a theme that I returned to a lot during the competition with a decent amount of success. Later, I fine-tuned GLACIER on timsTOF data (both positive and negative mode) to generate 9.8M simulated spectra for training other ranking models. I also pre-simulated ~839k spectra for unmeasured COCONUT natural products to retrieve parent scaffolds for novel-structure generation, and scored candidates directly against forward-simulated spectra at inference time.

- I have serious doubts that my current ranking ensemble slop is a solution that extends into the real world. You can almost certainly outperform it with a single Transformer based model that learns bond-cleavage and molecular fragmentation well.

- GLACIER is really really good. It was the most important model in almost all ablations I ran. If I had to do this competition again I would spend even more time re-reading the GLACIER paper and messing with the model. As mentioned before, I mostly fine-tuned it by adding timsTOF instrument conditioning, extra neutral-loss channels (-H2O, -2H2O, -CO2, -CO), native negative-mode training on ~290k spectra across [M-H]-, formate, and [M+Cl]- (the released checkpoint had zero negative spectra), and a contrastive fine-tuning stage against hard same-formula isomers. 

- Before investing heavily in generating new molecules, I ran a "haystack" stress test to answer a basic question: if a generator actually produces the right molecule, can the ranking models pick it out—or will thousands of wrong guesses drown it out? I took 99 unseen molecules absent from the database and hid each true answer inside 1,000 to 10,000 plausible wrong molecules with the exact same chemical formula. Even in a haystack of 10,000 candidates, the ensemble still ranked the true Enveda natural product **#1 on 40% of queries** (and inside the **Top 25 on 67%**, or **80%** at 1,000 candidates), indicating that the bottleneck on novel compounds was *generating* the right candidate rather than *recognizing* it—which directly motivated the creation of Stage 6 in the pipeline.

- Near the end of the competition, I was having a lot of trouble improving the pipeline's ability to distinguish between close isomers. I initially suspected that telling close isomers apart came down to subtle differences in relative peak heights, so I ran three local tests:

  1. Kept every peak's mass fixed while shuffling, flattening, or coarsening its height, then rescored queries with my frozen models.
  2. Compared real close-isomer spectra against GLACIER's simulations, then spliced real peaks back into the simulations by mass range and height tier to see which regions actually moved accuracy.
  3. Checked ~29,000 measured close-isomer pairs to see which chemical fragments explained the peaks that differed.

  The results flipped my intuition: my encoders already read peak heights (mostly at a coarse big-vs-small level), and on peaks that two close isomers share, their heights agree almost as closely as repeat measurements of the exact same molecule, while tiny peaks (< 5% height) add almost nothing. **What actually separates close isomers is which strong, higher-mass peaks (≥ 5% height, m/z ≥ 150) appear at all**. 80% of the time, a peak stronger in one isomer comes from a fragment only that isomer can form. This indicated that GLACIER was blurring isomers together and directly shaped the final week of the competition: I invested in **AnaCross** (a neural comparator that checks each query against measured spectra of closely related molecules) and three from-scratch exact-mass forward simulators (**FIORA-timsTOF v2**, **FIORA-G3**, and **RingExo-416**) designed to predict sharper isomer-specific fragments. Adding the last two, FIORA-G3 and RingExo-416, drove my final `+0.010` to `+0.012` jump on the private leaderboard.

# Fin

Thanks for reading! If you have questions, suggestions, or just want to chat, feel free to reach out on [Twitter](https://x.com/deanodotdotdot) or email me at [deanodotdotdot@gmail.com](mailto:deanodotdotdot@gmail.com).

Extra details about the solution are included below for those who are especially curious.

# Model Appendix

## At a Glance

| Model | Stage | Family | Origin | Role in Pipeline |
|---|---|---|---|---|
| **Contrastive Ranker (`ens4`)** | 5A & 5B | Dual-encoder InfoNCE bi-encoder | **Fine-tuned / warm-started** (pretrained DreaMS spectrum tower + MLP structure tower) | Fast Top-100 shortlisting (5A) + `20.2%` of core spectral combiner (5B) |
| **FLARE (`v1` + `v2`)** | 5B | Bidirectional peak-to-atom MaxSim | **Custom architecture**, warm-started from pretrained DreaMS + GLACIER Graphormer | Primary cross-modal reranker (`42.4%` combined weight in core combiner) |
| **Subformula Ranker (`W13-C1 v2`)** | 5B | Dual-head Subformula Transformer + Graphormer | **Mostly from scratch** (scratch subformula Transformer + FP head; Graphormer head warm-started from GLACIER v2) | Orthogonal subformula & neutral-loss scoring channel |
| **AnaCross (`F7-AnaCross`)** | 5B | Peak Cross-Attention + Slate Transformer | **Trained completely from scratch** | Relative-spectrum comparator over measured structural analogues (2-seed ensemble) |
| **GLACIER v2 (pos + neg)** | 5B | 2D Graphormer + Membership-Attention Transformer | **Fine-tuned** from public GLACIER release | Core timsTOF forward MS/MS simulator (pos & neg modes) |
| **ICEBERG 2.1 timsTOF** | 5B | GGNN fragmentation DAG + Set Transformer | **Fine-tuned** from public ICEBERG 2.1 release | Forward simulator backfill for `[M+Na]+` / `[M+K]+` adducts |
| **FIORA-timsTOF v2** | 5B | Edge-GINE GNN + Fragment Competition Transformer | **Trained completely from scratch** | Forward simulator blended into the forward-physics slot |
| **FIORA-G3** | 5B | Hybrid Graphormer + Edge-GINE + SwiGLU Transformer | **Trained completely from scratch** (Stage-1.5 + real-timsTOF NP Stage-2 50/50 ensemble) | Forward simulator routed on non-`Na/K` adducts inside the forward slot |
| **RingExo-416** | 5B | Line-Graph GatedGCN + Ring Supernodes + Cascade Transformer | **Trained completely from scratch** | Forward simulator routed on `[M+Na]+` / `[M+K]+` adducts inside the forward slot |

---

## 1. Stage 5A (and 5B): Fast Contrastive Retrieval

- **Contrastive Ranker (`ens4`)** — *Fine-tuned / warm-started from pretrained DreaMS; structure tower trained from scratch.*
  - **Architecture:** Dual-encoder InfoNCE bi-encoder. The **spectrum tower** starts from a pretrained DreaMS Pre-LN Transformer (7 layers, 8 heads, `d = 1024`, 980-dim Fourier `m/z` + 44-dim peak MLP) with pairwise Graphormer `Δm/z` attention bias, extended low-frequency Fourier `m/z` (2000/4000 Da), and additive adduct + 5 eV multi-hot collision-energy embeddings, outputting an L2-normalized precursor token. The **structure tower** is a 2-layer GELU MLP (`4096 → 2048 → 1024`, L2-normalized) over count-binned Morgan/RDKit fingerprints.
  - **Training & Role:** Trained with InfoNCE and same-formula hard negatives using real spectra augmented with GLACIER-simulated spectra; `ens4` averages 4 z-scored checkpoints (including EMA runs). Because structure embeddings can be scored cheaply via dot products, it powers **Stage 5A** shortlisting (combined with database/natural-product priors and the formula score) and also contributes `20.2%` of the core **Stage 5B** spectral combiner.

## 2. Stage 5B: Cross-Modal & Comparative Rerankers

- **FLARE (`v1` + `v2`, 99.9M params each)** — *Custom architecture trained end-to-end, warm-started from pretrained DreaMS and GLACIER's Graphormer.*
  - **Architecture:** ColBERT-style bidirectional late-interaction reranker. The **spectrum tower** (7-layer, 8-head DreaMS Transformer) projects every peak token to L2-normalized `d = 128` alongside learned softplus per-peak importance weights. The **molecule tower** (5-layer 2D Graphormer with shortest-path-distance and edge-path attention bias) projects every heavy-atom token to `d = 128`.
  - **Scoring:** Computes weighted bidirectional peak-to-atom MaxSim (`α · s_{P→A} + (1 − α) · s_{A→P} + γ · ⟨g_p, g_a⟩`) trained with InfoNCE + exact-formula hard negatives. Keeping both `v1` (`18.2%`) and `v2` (`24.3%`) intact accounts for `42.4%` of the core spectral combiner.

- **Subformula Ranker (`W13-C1 v2`)** — *Spectrum tower and fingerprint head trained from scratch; Graphormer head warm-started from fine-tuned GLACIER v2.*
  - **Architecture:** MIST-style dual-head Subformula Transformer + 2D Graphormer. The spectrum tower embeds the top-4 candidate subformulas per peak with a continuous Fourier `m/z` residual into a 6-layer, 8-head Pre-LN Transformer (`d = 384`) with pairwise subformula neutral-loss (`f_i − f_j`) and continuous `Δm/z` attention bias. **Head 1** predicts a 5,286-bit fingerprint (`Morgan-4096 r=2 | MACCS-166 | Morgan-1024 r=3`), while **Head 2** scores candidates with a 2D Graphormer + bidirectional MaxSim.

- **Relative-Spectrum Comparator (`F7-AnaCross`, 6.7M params, 2-seed ensemble)** — *Trained completely from scratch.*
  - **Architecture:** A shared 4-layer Pre-LN peak-token Transformer (`d = 256`, 8 heads, Fourier `m/z` + neutral-loss features) encodes the query and up to 8 measured structural relatives per candidate (`Tanimoto ≥ 0.35`, `|ΔM| ≤ 200 Da`), followed by 2 layers of peak Cross-Attention (with direct and `ΔM`-shifted Gaussian peak-pair bias), multi-head pooling over relatives, and a 2-layer permutation-equivariant Slate Transformer comparing rival candidates jointly.
  - **Blind-Twin Calibration:** Outputs `z = real − blind` (subtracting a pass with query peaks masked to zero) so the model contributes strictly genuine relative-spectrum evidence and exactly `0` when a query has no informative peaks.

## 3. Stage 5B: Forward Spectrum Simulators (Structure → Predicted MS/MS)

All five forward simulators live inside the core combiner's `37.4%` forward-physics slot and are scored against measured query spectra using cosine and/or spectral entropy similarity:

- **GLACIER v2 (`pos` + `neg`)** — *Fine-tuned from the public GLACIER release.*
  - **Architecture:** Two-stage 2D Graphormer + Membership-Attention Transformer. A 5-layer Graphormer + 3-layer autoregressive decoder predicts depth-`≤ 3` connected bond-cut fragments; a timsTOF-conditioned 5-layer Graphormer + 3-layer Membership-Attention decoder predicts fragment intensities and gated `-H2O / -2H2O` loss channels. I fine-tuned dedicated positive- and negative-mode timsTOF models with a Stage-3 contrastive hard-isomer loss.

- **ICEBERG 2.1 timsTOF** — *Fine-tuned from the public ICEBERG 2.1 release.*
  - **Architecture:** Two-stage Gated Graph Neural Network (autoregressively growing a depth-`≤ 3` fragmentation DAG) + Set Transformer intensity predictor conditioned on timsTOF metadata, used specifically as `[M+Na]+` and `[M+K]+` backfill.

- **FIORA-timsTOF v2 (16.0M params)** — *Trained completely from scratch.*
  - **Architecture:** Pure-PyTorch 8-layer Edge-GINE GNN (6 structural + 2 FiLM-conditioned on adduct/instrument/CE, `d = 352`) → subgraph mask pooling (`≤ 256` multi-cut fragments) → 3-layer Pre-LN Fragment Competition Transformer (`d = 320`, 8 heads), trained with a differentiable cosine + entropy loss.

- **FIORA-G3 (27.6M params, stereo-free)** — *Trained completely from scratch.*
  - **Architecture:** 8 FiLM-conditioned hybrid Graphormer (shortest-path + bond bias + virtual node) + Symmetric Edge-GINE + SwiGLU blocks (`d = 384`, `d_edge = 224`, 8 heads) → condition-aware atom-salience fragment pooling (`≤ 384` fragments × 6 carriers × 5 H-shifts at `0.0001 Da` exact mass) → 4-layer SwiGLU Cross-Fragment Transformer (`d = 320`, 8 heads) + 36 parent neutral losses. Deployed as a 50/50 ensemble of the general Stage-1.5 checkpoint and the real-timsTOF natural-product Stage-2 fine-tune, routed on non-`Na/K` adducts (`0.35` slot blend, entropy similarity).

- **RingExo-416 (30.5M params, stereo-free)** — *Trained completely from scratch.*
  - **Architecture:** 9 layers of edge-gated atom GatedGCN (`d = 304`) + bond-angle Line-Graph edge-to-edge message passing (`d = 192`) + explicit SSSR ring-system supernodes (`≤ 16` rings, `d = 176`) with FiLM conditioning → 4-layer mass-ordered Cascade Transformer (`d = 320`, 8 heads) with pairwise `Δm/z` exact neutral-loss attention bias, predicting 416 exocyclic and intra-ring cleavage fragments at `0.0001 Da`. Routed specifically on `[M+Na]+` and `[M+K]+` adducts (`0.35` slot blend, entropy similarity).

## 4. Stage 5B: Library Promotion & Score Fusion

- **Reference-Library Promotion:** Candidates matching the 2.24M-spectrum reference library (plus 846 CC0 MetaSci timsTOF spectra) with `≥ 4` matched fragment peaks, spectral entropy `≥ 0.75` (`≥ 0.80` for precursors `≤ 350 Da`, `≥ 0.90` for synthetic reference entries), and linear fragment cosine `≥ 0.50` (using a `0.75 × max + 0.25 × min` blend across polarities when both `+` and `−` spectra exist) are promoted directly ahead of unpromoted candidates.
- **Variance-Locked Combiner (`combiner_v2`) & Multi-Scan Pooling:** Across a query's multiple scans/collision energies, matcher scores are aggregated with `LogSumExp` pooling. The four core spectral channels (`ens4` `20.2%`, forward-simulator slot `37.4%`, `FLARE v1` `18.2%`, `FLARE v2` `24.3%`) are z-score calibrated and combined with non-negative weights under an exact `stdR == 1.0` variance lock (0% prior shrinkage, preventing database priors from overpowering spectral evidence when new models are added), then combined with the variance-locked `W13-C1 v2` and `F7-AnaCross` channels plus fragment/analogue/batch-networking terms.

# Submissions Appendix

A rough timeline of key submissions.

| Public LB | Gain | Key Change |
|---:|---:|---|
| `0.188` | — | Non-neural baseline: database priors, formula score, and reference-library matching. |
| `0.264` | `+0.076` | Added the first neural model: a modified **DreaMS** contrastive ranker trained on real measured spectra. |
| `0.348` | **`+0.084`** | **Largest single jump:** used **GLACIER** to simulate 3.26M spectra for 815k unmeasured molecules and retrained the DreaMS ranker on real + simulated spectra. |
| `0.392` | `+0.044` | Used GLACIER directly at inference time to simulate spectra for each query's Top-100 candidates and score them against the measured peaks. |
| `0.425` | `+0.033` | Added chemistry-grounded scoring signals: direct fragment/water-loss matching, structural analogue matching, and natural-product priors. |
| `0.461` | `+0.036` | Fine-tuned GLACIER for timsTOF instruments and trained a native negative-mode GLACIER (replacing a proton-shift workaround), plus spectral-entropy library matching. |
| `0.473` | `+0.012` | Added **FLARE**, a fine-grained cross-modal reranker aligning individual MS/MS peaks directly against candidate atoms. |
| `0.486` | `+0.013` | Switched to a calibrated score combiner (keeping database priors from overpowering spectral evidence), fixed mass-calibration/scoring bugs, and tightened library-match rules. |
| `0.508` | `+0.022` | Added a neural structural-analogue comparator, better multi-scan/collision-energy pooling, my first from-scratch forward simulator, and **Stage 6 novel-structure generation**. |
| `0.510` | `+0.002` *(+0.010–0.012 private)* | Final-day addition of two stronger from-scratch forward simulators—one routed to standard adducts and one routed to sodium/potassium adducts. |

The final private leaderboard score was `0.447` for my selected submission (12th place). My best private score was `0.449`, from a submission I did not select.

# Citation

deanodotdotdot. 12th Place Solution.  https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/12th-place-solution-dreams-glacier-and-the-bitter. 2026. Kaggle