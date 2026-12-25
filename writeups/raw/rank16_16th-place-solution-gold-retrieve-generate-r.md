<!-- rank: 16 | team: 24/365 | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/16th-place-solution-gold-retrieve-generate-r -->
#  16th Place Solution (Gold): Retrieve, Generate, Rerank

First of all we would like to thank Kaggle, Enveda and the CASMI 2026 organizers for hosting this competition. We also thank everyone who shared notebooks and data.

Team 24/365: aypyaypy, isakatsuyoshi, jjinho, pavelsavchenkov, ttyn4519 (Kaggle usernames). This is a team solution.

## Summary

We finished 16th of 7,425 teams in [Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra), with a private score of 0.440:

| Final | Public | Private | Private rank |
| --- | --- | --- | --- |
| 59762856 (GORA + APRIO) | 0.541 | 0.440 | 16 / 7,425 |

<br/>

Our best public score, 0.569 (6th on the public leaderboard), came from our other final (59868045), a fusion with a public notebook; it scored 0.433 on private.

Our solution combines two pipelines that we built ourselves:

- **GORA**, our main pipeline. It gathers candidate structures from databases, generates new ones for molecules that no database holds, and ranks them with a cascade of neural and LightGBM models.
- **APRIO**, a second, independent pipeline. It began as our rebuild of a public notebook stack, with every model retrained by us, and then gained four stages of its own.

The submitted list keeps GORA's first guess and uses APRIO only to help order guesses 2 to 25 (Figure 1).

Three lessons shaped the result:

1. **Trust local validation over the public board.** The public leaderboard held only about 127 molecules, so one molecule moved the public score by about 0.008. We built a local score weighted to our estimate of the hidden test's make-up, and it proved a better guide than the public board (see "How GORA developed"). When we overruled it, it cost us (lesson 3).
2. **A weaker second pipeline still helps, if it never picks the first guess.** On its own, APRIO scored below GORA. Fused with our final GORA versions, with GORA's first guess kept, it added +0.004 to +0.006 on private (+0.020 on public). When we let a learned fusion change the first guess, it lost on a held-out panel.
3. **Our costliest mistake.** We removed a popularity re-ranker from GORA because the public board rewarded it (+0.017). Our local score said to keep it, and the private board agreed: removing it cost about 0.02 on private.

**Our winning submission is clean: it runs no public notebook and loads no public notebook's outputs or weights.**

## The task

Each test molecule comes with 1 to 5 LC-MS/MS spectra. A submission ranks up to 25 candidate 2D structures for each molecule. The metric is MRR@25: a correct first guess scores 1, a correct second guess 1/2, and so on, and 0 if the answer is not in the top 25.

A guess counts when its first InChIKey block matches the answer's after RDKit tautomer canonicalization, so stereochemistry and tautomer form never score.

The hidden test is mostly natural products measured on timsTOF instruments. We expected many of its molecules to be in no structure database, so a pipeline has to generate candidates as well as look them up.

## Our solution at a glance

![Figure 1: The submitted pipeline (GORA sets the first guess; APRIO helps order guesses 2–25)](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F557179%2F14e83463fa719bf2bb2e2c3c22d56791%2FFigure%201%20v2.png?generation=1797446055361046&alt=media)

Reading Figure 1 from top to bottom:

1. Candidate structures come from two databases: our training structures plus COCONUT, and PubChem.
2. GORA's search models shortlist 500 candidates per molecule. Rankers and attention models narrow them to a window of 100, and a final LightGBM stage orders the top 25.
3. On the side, GORA generates new structures from its best candidates, for molecules that are in no database. The best of them merge into the list.
4. An isomer stage may swap a same-formula isomer into first place.
5. APRIO builds its own top 25 independently. The fusion keeps GORA's first guess and merges the two lists for ranks 2–25 by reciprocal rank fusion (RRF: each list contributes 1/(k + rank) to a candidate's score).

## Validation: how we decided what to trust

The public board was too small to judge changes on: one molecule moved it by about 0.008. We judged changes locally, and over the competition we learned which local measure to trust.

### Local questions

We built 7,951 local questions from 11 public spectral libraries (3,238 from enveda-180, 3,584 from eight natural-product libraries) and split them into five folds. Each question belongs to one of three classes that mimic the test set:

| Class | What it tests | What is hidden from the pipeline | Weight (November) |
| --- | --- | --- | --- |
| 1 | Library match | The question library's spectra | 0.15 |
| 2 | Known structure, unseen spectra | Every spectrum of the answer; the structure stays in the candidate databases | 0.45 |
| 3 | Novel structure | As Class 2, and the structure is also barred from every candidate source and from simulated training spectra | 0.40 |

<br/>

Only a generation stage can answer a Class 3 question, so Class 3 measures performance on novel molecules.

Two rules kept the local reads honest:

- **No leakage across folds.** Each question is answered by the copy of every learned model that did not train on its fold. Anything tuned on these questions was fitted on folds 0–2 and read on folds 3–4.
- **Changes, not levels.** Local scores sat above the public board: our 0.489 public submission scored 0.536 on the enveda-180 questions. So we read each change as a paired, per-question difference against the version before it.

### First attempt: a card of seven estimators

Until late November, seven estimators each read a change on a different subset of questions: by library group, by natural-product share, and in the worst case. One of them scored only the enveda-180 questions.

Their mean, weighted by how well each had predicted 14 earlier public-board changes, gave the expected gain. We submitted a change when it reached +0.005 or more and no key estimator fell below −0.005.

### What broke it

APRIO's forward-model stage lifted the enveda-180-only score from 0.500 to 0.602, level with GORA. The same build scored 0.428 on public.

We found no leak. The enveda-180 questions are screening chemistry, while the hidden test is mostly natural products measured on timsTOF. A score built on the wrong population can rise while the test score falls.

### The fix: a local score weighted to the test

From November 27, GORA's changes were judged on a new local score, and from December 5 the whole team used it, APRIO included. It read the APRIO build above at about 0.441, close to that build's public 0.428.

- **Mix.** The same 7,951 questions are split into eight kinds by class and chemistry, for example natural products measured on other instruments, or enveda-180 compounds. Each kind is weighted to our estimate of the hidden set's make-up: natural products carry about 55% of the Class 1 + 2 weight, and enveda-180 about 6%.
- **Library matches.** For a change that involves a learned model, Class 1 gains count at 40% and losses in full.
- **On the public scale.** The local score is reported as a reference submission's public score (0.510) plus the paired gain, so it reads as a predicted public score.
- **Sealed test set.** A change whose local gain was above one standard error (SE) earned a single read on a sealed set of 3,576 questions, which share no answer with the local questions.
  - It was accepted if the pooled local + sealed gain reached 2 SE, with the sealed part above 0.
  - It also had to hold for any plausible test make-up: every composition corner above −2 SE, and no kind that could be 5% of the hidden set losing more than 0.02 at z < −2.5.
- **Outside panels.** A panel runs the real Kaggle kernel end to end on outside spectra. We scored only copy-free molecules: none of their query spectra has a same-ion library spectrum at cosine ≥ 0.99.

| Panel | Molecules |
| --- | --- |
| Natural products, Class 2, Orbitrap | 297 |
| Natural products | 120 |
| Natural products, Class 2 | 195 |
| The host's enveda-180 structures absent from the training set | 431 |
| Drug-like library matches whose answers are in the training set | 499 |

<br/>

  Copy-free, the five panels pool to 1,311 molecules.

**Did the local score track public?** For GORA versions without the popularity re-ranker, yes: 0.512 locally against 0.508 on public, and about 0.519 against 0.517. With the re-ranker, the local score sat about 0.03 above public: 0.522 against 0.491, and 0.529 against 0.500. The private board sided with the local score (see "Our costliest decision" below).

## GORA, our main pipeline

### Finding candidates

A molecule only scores if its answer reaches the candidate list. GORA therefore combines two structure databases with structures it generates for molecules that are in neither.

| Source | Size | Use |
| --- | --- | --- |
| Training structures + COCONUT (October 2026) | 724,588 structures | Proposed when it has library spectra or is in COCONUT |
| PubChem Compound Extras (2026-09-27) | 92,974,869 structures | Mass window ±max(10 ppm, 0.002 Da); the 20,000 best-documented per molecule |
| Generated structures | 300 products, then 2,000 in a second pass | Built from the top candidates after the first scoring |

<br/>

Generation runs after the first scoring:

1. **First pass.** The top 40 candidates seed 300 products. They come from one-step analogue edits (including 40 medicinal-chemistry edits), positional-isomer walks, and BRICS recombination of the top 3 (BRICS cuts molecules at standard bonds and recombines the fragments). The best 48 are scored, and up to 8 are kept.
2. **Second pass.** 400 parents give 2,000 products, of which 96 are scored. Its promotions to first place are held to those of the first pass.
3. **Analogue seeds.** Up to 12 library structures whose spectra resemble the query (cosine ≥ 0.2 over 2.54M library spectra) join the second pass as BRICS seeds.
   - Local score: +0.0066 ± 0.0008 (all folds), all of it on novel-molecule questions.
   - Sealed test: +0.0096 ± 0.0012.

Generated products are scored by the search, attention and forward models, never by the final stage. With generation in place, the answer was in the top 25 for 57.4% of the novel-molecule (Class 3) local questions.

### Ranking: a cascade

Each stage hands a shorter list to a more expensive model. Below, z(·) is a z-score. Figure 2 shows the three neural models in the cascade.

1. **Search: five graph-encoder models**, one per fold, with their cosines averaged.
   - Each model (9.3M parameters) pairs a 4-layer transformer over peaks with an 8-layer message-passing network over the molecular graph, both 512-d.
   - Loss: InfoNCE against 16 hard negatives of the same mass, plus a fingerprint-bit auxiliary loss at weight 0.5. AdamW 3×10⁻⁴, batch 256, 20 passes.
   - Data: the competition spectra, plus 412,031 COCONUT structures with spectra simulated by our forward model (30% of draws).
2. **Shortlist.** Score = z(search) + 0.1 × z(documentation prior) + 4 × library cosine. The top 500 continue.
3. **First ranker.** LightGBM LambdaRank on 26 features (2,000 rounds, learning rate 0.05, 63 leaves), trained on 239,910 out-of-fold lists (117.5M rows).
4. **Library gate.** If a library match with cosine ≥ 0.95 is in the top 100, that molecule switches to a hand-set blend.
5. **Forward model and window.** Our forward model predicts a spectrum from a structure (15.9M parameters, 180k steps on 267,705 compounds and 1.43M spectra). It scores the top 300. The top 100 by z(ranker) + 0.5 × z(forward) form the window.
6. **Attention models.** Five cross-attention models (8 layers, width 384) read peaks, atoms and bond cuts together. They are trained with a listwise loss on 15 mined negatives, and their scores are averaged.
7. **Final stage.** LightGBM LambdaRank (300 rounds, 15 leaves, 51 features, including analogue features) orders the window.
   - Ranks 2–25 are then re-ordered by a second LightGBM model with nine PubChem popularity columns, and by a transformer listwise stage across the window (3 seeds).
   - The first guess stays.
8. **Generated structures.** A LightGBM LambdaRank model orders them.
   - One takes first place when its probability p ≥ 0.3 and 0.75p exceeds the leader's.
   - The others merge into ranks 2–25, re-ordered with help from five models of public architectures that we retrained on our data.
9. **Isomer stage.** Many misses are same-formula isomers of the answer.
   - Within the leader's same-formula group, a LambdaRank model may move one entry from ranks 2–10 to first place (margin 0.5).
   - A guard vetoes the move when the promoted entry is the popularity re-ranker's top row in the window and the leader is not a generated structure.
   - An earlier version gained +0.0067 ± 0.0013 locally. On the full GORA pipeline it gained +0.0108 ± 0.0015 locally and +0.0025 ± 0.0021 on the sealed test.
   - On the leaderboards it moved GORA from 0.517 to 0.521 on public and from 0.434 to 0.436 on private, both within noise.

![Figure 2: GORA's three neural models (search, forward and attention)](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F557179%2F932eebabf85437f825e8ebbbe6978e63%2FFigure%202%20v2.png?generation=1797446173708880&alt=media)

### Our costliest decision: removing the popularity re-ranker

Until December, GORA ended with a popularity re-ranker: six LightGBM models that re-ordered the final list by PubChem popularity, first guess included.

We submitted two GORA versions with and without it (Figure 3):

- **Public** rose by 0.017 both times when we removed it. On a board of about 127 molecules, that is roughly two first guesses.
- **The local score** fell by about 0.01 both times.
- **We followed public.** On December 11 the version without the re-ranker became our main GORA, and every GORA + APRIO final is built on it. The popularity models survive only inside the isomer stage's guard.
- **Private** fell by 0.019 to 0.021. It is the largest loss we can trace in our final selection.

![Figure 3: Dropping the popularity re-ranker (local and private agreed, public did not)](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F557179%2F5a998cb38ad5c4535c2f5637a18376b5%2FFigure%203%20v2.png?generation=1797446194160892&alt=media)

### How GORA developed

The table lists every GORA version that we submitted on its own, in date order. The local score is the weighted local score from the Validation section, on the public scale. It was defined on November 27, so earlier versions have none, apart from the reference version it is anchored to.

| Submitted | GORA version | Local score | Public | Private |
| --- | --- | --- | --- | --- |
| Oct 22 | Early GORA | — | 0.489 | 0.428 |
| Nov 24 | Reference version; the local score is anchored to its public score | 0.510 | 0.510 | 0.431 |
| Nov 30 | + second generation pass, promotion of confident generated structures, and the popularity re-ranker | 0.522 | 0.491 | 0.452 |
| Dec 1 | The Nov 30 version without the popularity re-ranker | 0.512 | 0.508 | 0.433 |
| Dec 2 | The Nov 30 version + isomer stage | ≈0.533 | 0.495 | 0.456 |
| Dec 4 | The Nov 30 version + analogue seeds | 0.529 | 0.500 | 0.455 |
| Dec 8 | The Dec 4 version without the popularity re-ranker | ≈0.519 | 0.517 | 0.434 |
| Dec 9 | The Dec 4 version + a refitted ranker for generated structures | — | 0.503 | 0.455 |
| Dec 11 | The Dec 8 version + isomer stage and its guard (**final GORA**) | ≈0.529 | 0.521 | 0.436 |
| Dec 12 | The Dec 8 version + the top-25 re-scorer (a LightGBM LambdaRank model that re-scores GORA's top 25) | ≈0.532 | 0.519 | **0.458** |
| Dec 12 | As above, but the re-scorer never replaces a library first guess with a generated structure | ≈0.526 | 0.523 | 0.451 |

<br/>

≈ marks local scores read on approximate lists, rebuilt from the lists of neighbouring versions. For Dec 2 it is the Nov 30 version's score plus the isomer stage's measured gain.

Over the nine versions with a local score, the local score ordered them much as the private board did (Spearman 0.87). The public board did not: its order had −0.18 correlation with private, and 0.05 with the local score.

## APRIO, our second pipeline

Fusion gains come from difference, so we built a second pipeline and kept it apart from GORA.

- **Origin.** APRIO began as a rebuild of the public 0.500 "APRIOR stack" notebook (omerfarukmerey, which builds on taeyangg4's 0.495 and goodpjw's 0.498). We retrained every model.
- **Independence rule.** APRIO could re-implement GORA's methods, but no GORA weights, lists, scores or features could enter it.
- **Final version.** The version we fused in the finals became our standard APRIO on December 7.

![Figure 4: APRIO, our second pipeline (a rebuilt public stack, then four stages of our own)](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F557179%2F31cc9f456a7836a3d76025625a1a0617%2FFigure%204%20v2.png?generation=1797446264206020&alt=media)

1. **Rebuilt public stack.**
   - Engine 1: FPNets A, B and full1 on Ahmed Berat Özer's MIT code, retrained by us (40k steps each), and a DreaMS fingerprint model fine-tuned by us. A LightGBM LambdaRank model ranks their candidates (4 seeds × 500 rounds, 160 features, 1.2M rows).
   - Engine 2: our own engine (MIT), in place of the public one.
   - Other parts: our own PubChem tier (about 106M rows), ICEBERG and GLACIER spectrum simulation (MassSpecGym checkpoints, which the host allows), and a clean-room re-implementation of the public FR re-ranker.
   - We removed the public stack's promotion of external-library matches to first place (see "What didn't work").
2. **List rules.**
   - Training-set screening compounds (enveda-180, not natural products) move to the end.
   - Up to three BRICS products enter at ranks 3–5 when their forward-model score beats rank 3's.
3. **Forward-model stage.** RRF (k = 10) merges the list with two forward-model rankings:
   - a small NEIMS-style MLP;
   - GORA's forward-model recipe, re-implemented for APRIO and trained from scratch with the same fold split.
4. **Learned re-rank.** LightGBM LambdaRank, 5 seeds, 33 features.
   - 21 come from our earlier APRIO re-ranker: list position, forward-model scores and each earlier stage's rank.
   - 12 are new: our own NP-likeness table (Ertl's method on COCONUT and a 1M-structure PubChem sample), PubChem evidence (rank, popularity, ppm), a library flag and a similarity term.
5. **Rescue package.** Our own BRICS-style generator (715,048 structures at deployment) is seeded by the 32 nearest library neighbours and the re-rank's top 5.
   - A learned rescue ranker, a gate and a calibrator place the best rescue structure at the first rank ≥ 2 where its probability beats 6 times the list's remaining mass.
   - Further rescue rows then fill the tail.
   - The first guess never moves. Rescue rows enter about 97% of lists.

How APRIO developed:

| APRIO version | Local score | Public | Private |
| --- | --- | --- | --- |
| Early version, forward-model stage tuned on the enveda-180-only score | 0.441 (enveda-180-only 0.602) | 0.428 | 0.355 |
| Earlier learned re-rank, external-library promotion removed | 0.475 | 0.467 | 0.388 |
| **Final APRIO** (learned re-rank + rescue package), submitted only in fusions | 0.491 | — | — |
| Final APRIO + a contrastive re-rank | 0.502 | 0.470 | 0.400 |
| Final APRIO + the baseline list's first guess added at rank 2 | — | 0.475 | 0.397 |
| Final APRIO + a stacked re-rank, first guess frozen | 0.501 | 0.482 | 0.400 |

<br/>

On its own, APRIO was weaker than GORA on private: its best was 0.400, against 0.434–0.455 for the GORA versions in the fusion table below.

What APRIO taught us:

- **A score on the wrong population misleads.** APRIO's forward-model stage was chosen on the enveda-180-only score and pre-registered on fold 0, and it held on the four other folds. Public did not follow (0.428), because those questions are not the hidden test's chemistry. This moved the whole team to the weighted local score.
- **Re-rankers tuned on local questions overshot.**
  - A stacked re-ranker was registered at a predicted public 0.500 and scored 0.444.
  - The contrastive re-rank gained +0.0104 ± 0.0032 locally but lost about 0.028 on two natural-product panels.
  - In one sealed-test read, only 38% of a local gain survived.
- **Rejected on the local score:**
  - natural-product priors (no gain, ≤ −0.0002);
  - an extra analogue channel (+0.0005 ± 0.0005). It reached the answer for 750 questions, but only 58 of those answers were new to the top 25.
- **A rule from December 9.** Changes to APRIO's first guess had failed on the panels, so every layer on top of the learned re-rank must leave that first guess unchanged. In the fusion, APRIO never touches first place at all.

## Fusing GORA and APRIO

- **Rule.** GORA's first guess is kept. Ranks 2–25 are merged by RRF with k = 3, then cut at 25.
- **Local read.** On the local questions (approximate lists, APRIO applied to every question), the fusion beat GORA alone by +0.0060 ± 0.0011, and by +0.0064 ± 0.0011 with GORA's isomer stage added.
- **Leaderboards.** The fusion added +0.020 on public to both GORA versions without the popularity re-ranker, and +0.004 to +0.006 on private. On the earlier version with the re-ranker, it was flat on private.

| GORA version | GORA alone (public / private) | GORA + APRIO (public / private) |
| --- | --- | --- |
| Popularity re-ranker removed | 0.517 / 0.434 | 0.537 / 0.440 |
| The same, plus the isomer stage (our final GORA) | 0.521 / 0.436 | 0.541 / 0.440 |
| An earlier GORA, with the popularity re-ranker | 0.503 / 0.455 | 0.512 / 0.454 |

<br/>

**Why GORA's first guess is pinned.** We also trained a learned GORA + APRIO fusion that could change the first guess. Built on GORA with the popularity re-ranker and analogue seeds, it gained about +0.01 on the local score (+0.0094 ± 0.0021 with APRIO's external-library promotion still in, a little more without).

- On the drug-like library-match panel (361 copy-free molecules) it lost 0.0191 ± 0.0060, gaining 1 first guess and losing 16. APRIO's own first choice was the new leader in 13 of those 16 losses.
- On the local questions the same kind of first-guess change paid off (247 gained, 133 lost), so the local score could not see this over-trust.
- With GORA's first guess pinned, the same fusion gained +0.0024 ± 0.0012 pooled over the five copy-free panels (1,311 molecules).

**How a change reached a submission.** In December a change entered a pipeline after the local score and one sealed-test read. The public board served only as a fail-safe.

## Final submissions

Four of our submissions scored our final private 0.440. All four fuse GORA without the popularity re-ranker with APRIO:

| GORA side | APRIO side | Public | Private |
| --- | --- | --- | --- |
| Popularity re-ranker removed, no isomer stage | Final APRIO | 0.537 | 0.440 |
| Final GORA: popularity re-ranker removed, isomer stage and its guard added (**selected final**) | Final APRIO | 0.541 | 0.440 |
| Final GORA, with a LightGBM LambdaRank re-scorer of GORA's top 25 allowed to replace a generated first guess | Final APRIO | 0.541 | 0.440 |
| Final GORA | Final APRIO, plus the baseline list's first guess at rank 2 and an isomer stage of its own | 0.534 | 0.440 |

<br/>

**Selected finals** (confirmed by a Kaggle API check after the deadline):

| Submission | What | Public notebook | Public | Private |
| --- | --- | --- | --- | --- |
| 59762856 | Our final GORA + final APRIO | no | 0.541 | **0.440** |
| 59868045 | GORA with the popularity re-ranker removed (no isomer stage) and the top-25 re-scorer, fused with cosmorin's public notebook "How to Reach 0.535" | yes | 0.569 | 0.433 |

<br/>

Our second final used a public notebook. Its 0.569 was 6th on the public leaderboard; it scored 0.433 on private.

Several unselected submissions scored higher on private, up to 0.458 (GORA with our top-25 re-scorer). All four of our 0.440 submissions are built on the GORA without the popularity re-ranker that the public board had favoured.

**Our winning submission (59762856) is clean.**

- It runs no public notebook and loads no public notebook's outputs or weights.
- Its code is our own or open-source (MIT / Apache-2.0). APRIO's design follows a public notebook, but we rebuilt every part of it.
- We trained every learned model in it. We compared every model file in APRIO's package with its published counterpart:
  - All neural-network weights and rankers differ: they are our retrains.
  - One small CPU-fitted model, the fragment network's stage-B LightGBM in APRIO's first engine, is byte-identical to the published file. We refitted it with the author's MIT builder and seed, and the fit is deterministic.
- The only outside pretrained weights are the ICEBERG / GLACIER checkpoints trained on MassSpecGym (which the host allows), and the DreaMS self-supervised model (code MIT, pre-trained weights CC BY 4.0), from which our fingerprint model is fine-tuned.
- Its inputs are 23 of our own Kaggle datasets, [ahmedberatozer/casmi26-training-code](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-training-code) (MIT) and the RDKit wheel.

## What didn't work

Our costliest mistake was removing the popularity re-ranker on the public board's evidence (see GORA). These other ideas lost on the local score, the outside panels or the board:

| Idea | Result |
| --- | --- |
| Removing GORA's popularity re-ranker | Public +0.017, private −0.019 |
| Tuning APRIO's forward-model stage on the enveda-180-only score | That score 0.500 → 0.602; public 0.428, private 0.355 |
| Stacked re-rankers on top of APRIO | One scored 0.444 on public against a predicted 0.500; another lost about 0.028 on two natural-product panels |
| A learned GORA + APRIO fusion allowed to change the first guess | −0.0191 ± 0.0060 on the drug-like library-match panel |
| Search models trained with harder negatives | Public 0.478–0.479 against 0.489 |
| Final-stage refits on rebuilt training data | Public −0.028 and −0.022 against 0.489 |
| Our forward model as a direct scorer | −0.012 to −0.041 |
| Search models limited to 128 peaks | −0.0132 ± 0.0066 on a 431-molecule panel |
| A same-formula isomer feature | −0.047 locally; it fixed 77 first guesses and broke 304 |
| Per-bit fingerprint recalibration | Gate AUC fell from 0.617 to 0.543 |
| Promoting matches from an external library to first place | −0.0055 locally; −0.066 and −0.059 on two panels |
| Natural-product priors and an extra analogue channel in APRIO | ≤ −0.0002 and +0.0005 ± 0.0005 on the local score |

<br/>

## External data and licences

- COCONUT (CC0).
- PubChem (NCBI, no restrictions).
- CC BY 4.0: ChEBI, LIPID MAPS, PubChemLite, LOTUS and TIMS-Bench.
- MassSpecGym (MIT).
- APRIO also uses:
  - public spectral libraries (GNPS/GNPS2, MassBank and MoNA, whose terms are set per record; MSnLib, CC BY 4.0), with every NIST-derived record removed;
  - NPAtlas (CC BY-NC 4.0, 116 pool rows);
  - the DreaMS model (code MIT, pre-trained weights CC BY 4.0).

We used no NIST library spectra and no model trained on them.

## Reproducibility

The host asks that the code and every intermediate behind a final submission be reproducible from data we are allowed to use. The host also accepts that retraining with our published code reproduces our weights within seed variation (discussions [745072](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745072) and [760397](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760397)). This section states what is in place as of 2026-12-16.

Our code is in one team repository. It holds:

- the training, validation and build code of both pipelines;
- the kernels of the two selected finals, with their builders;
- our licence records.

The repository and our Kaggle datasets are private for now.

### Inference

Each final kernel runs on one Kaggle T4 with internet off, within the 9-hour limit. For each one we keep its inputs, with their sha256, and the steps to rebuild it. The winning kernel's code is byte-identical to the copy pulled from Kaggle after the deadline; the other final's notebook has the same cell sources.

- **Environment.** The Docker image is pinned by digest, and RDKit comes from the 2026.03.3 wheel.
- **Inputs.** The winning kernel reads 25 datasets (23 of ours, plus [ahmedberatozer/casmi26-training-code](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-training-code) (MIT) and the RDKit wheel) and the outputs of 20 of our precompute kernels.
- **Hash pins.** APRIO's side pins every file by sha256. GORA's side pins its JSON models, and we keep the sha256 of GORA's core weights.
- **Build.** Scripts build the kernel from two of our earlier GORA kernels: an earlier full GORA, and the kernel that added the second generation pass.
  1. A chain of steps adds the final stage, the promotion of confident generated structures, the second generation pass, the analogue seeds and the final stage without the popularity re-ranker. It gives a GORA-only kernel and the GORA + APRIO base kernel.
  2. Two steps add the isomer stage, its guard and 12 speed patches to that GORA, giving the winning kernel's GORA script.
  3. A last step swaps that script into the base kernel.

  We re-ran all three steps on 2026-12-15 and 2026-12-16. Starting from the two earlier kernels, every output is byte-identical to what we ran on Kaggle: the 14 files of step 1 (code and metadata), the GORA script of step 2, and the winning kernel's code and metadata.

### Retraining GORA

Our reproduction kit goes from a clean checkout to trained models:

1. **Environment.** uv 0.8.10, Python 3.12.11, torch 2.13.0+cu130, 102 pins.
2. **Raw inputs.** Fetched and sha256-checked (about 23 GB).
3. **Base layer.** Rebuilt and checked byte for byte: 26 of 26 files identical.
4. **Branches.** Each branch is then trained in turn.

**Hardware and time.** We ran it on one RTX PRO 6000 Blackwell (96 GB), with 32 cores and 122 GB RAM.

- The final-stage branch took 19.6 h.
- The search, forward-model, validation and harness branches took about 62 h.
- The attention branch took about 8 GPU-hours.
- The whole chain is about 108 GPU-hours plus 13 CPU-hours.

**Checks of the rebuilt models against the shipped ones.**

| Check | Result |
| --- | --- |
| Attention models: the five rebuilt models swapped in, local score change | +0.0005 [−0.0009, +0.0020] |
| Final stage: rebuilt against shipped on all 7,951 questions (pass bar ≥ −0.006, fixed before reading) | +0.0010 on the test folds, −0.0010 on all folds |
| Search models, held-out MRR | 0.8772 rebuilt, 0.8773 shipped |
| First ranker, MAP@25 | 0.7282 rebuilt, 0.7310 shipped (−0.0028) |
| Generation trainers, re-run on the original inputs | Byte-identical files |
| Popularity re-ranker models, re-trained from their inputs | 6 of 6 byte-identical |

<br/>

### Retraining APRIO

- **Builds.** APRIO's own files are 142 files in 19 components. Each has a build script and a build record. We recomputed the sha256 of 133 of them, and all matched.
- **Deployed code.** Run fold by fold, it reproduces APRIO's local lists byte for byte on all 7,951 local questions.

### Known gaps (as of 2026-12-16)

1. **GORA's upstream tables and code.**
   - Of the tables the popularity models train on, the question bank and the library-cosine tables rebuild byte-identical, and the fingerprint columns agree within 4.6e-5. The window dumps of our validation harness that feed them were not re-run.
   - The code that validated the second generation pass's rule on promotions was lost, though the rule itself is in the pass's code.
   - Some builders still use paths on our own machine; their Kaggle inputs are pinned by sha256.
2. **GORA rebuild.** The final kernels load the original GORA files, not the rebuilt ones. Parity rests on the two branch checks and the per-model reads above. Verdicts for three remaining checks are not yet recorded.
3. **APRIO.**
   - **Runbook:** APRIO has none yet.
   - **Build records:** one model file has no build record, one record holds the hash of an older script version, and four others have no script hash. The input of the FR re-ranker has not been verified.
   - **Downloads:** two outside libraries have download logs but no download script, and 277 MassSpecGym rows come from a file missing from the download list. The raw downloads are no longer on disk.
   - **Licences:**
     - 104 third-party files (ICEBERG/GLACIER weights, ms-pred code, wheels) are kept as published, and the licence label of the dataset that holds them is unresolved.
     - 40 files we list as ours are byte-equal to public files; an earlier record says 42, and the difference is unexplained. A hash check placed 25 of them in deterministic tables: records, sampled sets and the stage-B LightGBM refit. Every model file was compared, so the other 15 are not model files.