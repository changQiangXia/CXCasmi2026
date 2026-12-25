<!-- rank: 18 | team: 赞美愚者 | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/18th-place-solution-forward-models-peak-level-r -->
# 18th Place Solution: Forward Models + Peak-Level Re-Ranking

Thanks to the hosts for a hard, carefully curated problem, and for answering our questions about external data.

We retrieve candidates by mass, score them with library search, five forward-model families trained from scratch and structure priors, order them with a learned ranker stack, and correct for the test's shift. This design, candidate retrieval followed by learned scoring, follows the CASMI winners CSI:FingerID and SIRIUS [1, 2].

| | what it is | public LB | private LB |
|---|---|---|---|
| **Final A** | ranker stack over five forward-model families; molecules with a strong library match keep an older list (the class-1 gate) | 0.438 | 0.409 |
| **Final B** (18th place) | the same stack with a 48-epoch MLP, plus the peak-level re-ranker XENC-M, a timsTOF correction, the CASMI 2022 reference library, and no gate | 0.443 | **0.438** |

The public LB has about 124 molecules (SE ≈ 0.04), so we decided on CV and external sets and used the public LB only as a veto.

**Six things carried the solution:**

1. **Forward models (structure → spectrum) trained from scratch on `train.parquet`.** The first one moved the public LB from 0.258 to 0.355, our largest single step; more *diverse* families kept paying until December.
2. **A learned ranker on out-of-fold evidence:** two LightGBM and two listwise-network groups, 3 seeds each, over 85 features.
3. **Training long enough.** Our forward models and network rankers had inherited an 8-epoch recipe; training longer and wider gave final A (CV +0.00381 over the previous stack, public 0.420 → 0.438).
4. **A peak-level re-ranker.** XENC-M reads a candidates × peaks grid with axial attention and never moves training-library structures: +0.0082 on CV and +0.0143 on 1,192 external molecules over its base list.
5. **Corrections for the test's shift:** a smaller prior weight on timsTOF queries, a label-shift offset for generated candidates, and removal of an inherited class-1 gate.
6. **Validation we could trust:** structure-grouped folds mirroring the submission, external sets, pre-registered readings, shuffled-spectra placebos.

![Flow diagram: a query of timsTOF spectra, candidates from three sources, 85 evidence features, a four-group ranker stack and a label-shift offset, then two lanes: final A (blue, class-1 gate, public 0.438) and final B (orange, XENC-M re-ranking, public 0.443)](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F20642732%2F08ae77a6e486ec14e474f0a7b4e0a53c%2Fpipeline.png?generation=1797310681082286&alt=media)

*The whole solution: candidates from three sources, 85 evidence features per candidate, a four-group ranker stack and a label-shift offset; final A (blue) then keeps the class-1 gate, final B (orange) re-ranks with XENC-M.*

## 1. The problem

Each test molecule comes with 1–16 MS/MS spectra measured on timsTOF (CE 20/40/60); we return up to 25 ranked structures, scored by MRR@25 per molecule. Two structures count as the same if they share the first InChIKey block after stereochemistry is removed and tautomers are canonicalised.

The hidden test has about 400 molecules and is rich in natural products. The official classes are:

1. public reference spectra exist;
2. the structure is in PubChem or COCONUT;
3. the structure is in neither.

Retrieval can score classes 1–2 plus whatever part of class 3 a generator reaches. Our planning estimate of the class-1 + class-2 share of the test, f₁ + f₂ ≈ 0.6–0.7, bounds what retrieval alone can score.

**Where the points were.** With the November constructions, CV MRR@25 was about 0.93 on the class-1 NP examples, 0.72–0.74 on class 2 (weighted by analog density) and about 0.27 on generation-reachable class 3. Outside class 3, recall was not the problem:

- answers missing from the candidate lists were rare: 2.6% of CV PubChem-only answers and 8.2% of external NP answers;
- 94% of in-list class-2 losses were same-formula isomers;
- measured spectra separate 62–68% of those error pairs.

So the limit was the evidence models, not physics. The work was mostly **ordering isomers**.

## 2. Validation

![Validation scheme in three panels: union-find components of linked spectra assigned whole to five folds; for each reporting fold, training and every choice on the other folds, and the views of the reporting fold; the chain for adopting a late change, ending in a public-LB veto line](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F20642732%2F4b1f4e25ce5dc783552defbe573a909c%2Fvalidation.png?generation=1797310751829248&alt=media)

*Structure-grouped folds, a nested dev split for every choice, views that each mimic one situation of the test, and the rule for adopting a late change; the public LB served only as a veto. The small graph in panel 1 is illustrative.*

**Folds.** Five folds, grouped by union-find over the official key, the supplied InChIKey14 and known conflict or near-copy rows. The CV mirrors the submission (same catalog, mass windows and ranker code); every CV feature comes from fold models and a fold-restricted library, and source flags are banned as features.

**Views.** Each view mimics one situation of the test:

| view | what it tests |
|---|---|
| A | seen structure; the query's measurement group is held out of the library |
| A_np | the 250 NP examples (class 1) |
| A_x | class 1 through references from other instruments |
| B / B_pc / C_gen | held-out structure, reachable via COCONUT / only via PubChem / only by generation |
| E | timsTOF twins |

**Weighting and selection.** Query weights mirror the expected class mix; class 2 is weighted by analog density (*dm*) or by density × popularity (*dpm*), and the **main cell** is their average. Epochs, configurations and hyperparameters are chosen on a nested, structure-grouped dev split inside the training folds; the reporting fold never takes part.

**External sets (evaluation only).**

- **External set v2:** 800 molecules from open libraries whose structures are in neither `train.parquet` nor MassSpecGym [3]. 486 of them are timsTOF synthetics.
- **CASMI 2022 answer spectra:** 392 structures. Final B also uses CASMI 2022 spectra as a reference library, so this exam is valid only for lists built without that library.
- **MycoMSBase:** 161 fungal natural products on timsTOF, our only external timsTOF natural-product set.

**Adopting a late change** required a combined estimator (inverse-variance CV + external) with a one-sided lower bound > 0, class-1 and timsTOF-NP guards, and a shuffled-spectra placebo. Each reading was pre-registered (hashed before it ran) and run once. The key readings (final A's stack, XENC-M, κ, gate off) were recomputed by an independent reimplementation, and veto lines for the public score were frozen before the score arrived.

## 3. Candidates, evidence and forward models

These are steps 1 and 2 of the overview figure.

**Candidates.** Every structure within ±10 ppm of the neutral mass, for every possible adduct, from three sources:

- the **pool**: training structures ∪ COCONUT (709,867 structures);
- **PubChem**: top 100 by fingerprint similarity, top 100 by analog score, top 50 by forward match, and the 50 most-deposited;
- **one-edit generation** for class 3: 52 edit templates on the top 300 parents of a learned parent ranker; a pre-ranker keeps 500 (before tautomer canonicalisation) and 350 (after).

**Evidence.** Each candidate gets 85 features:

| ranker feature group (85 features) | # |
|---|---|
| library search (entropy similarity; *s\** = best library similarity) | 4 |
| analog propagation | 5 |
| spectrum → fingerprint transformer M2 (in the "C" groups: model C, a wide-fingerprint variant) | 6 |
| mass / formula; query-level (s\*, list size, spectra, mass) | 10 |
| candidate source and generation details | 5 |
| **forward models, 5 families × 6** (log-likelihood, cosine, gaps, ranks) | 30 |
| PubChem popularity, split by depositor type | 11 |
| NP-likeness [8], fragment explanation, cross-instrument references, family consensus | 14 |

**Forward models.** All are trained on mass-decomposition peak annotations of `train.parquet`:

- an MLP on ECFP4, with a GrAFF-MS-style output [4];
- a GNN (8 layers, width 512);
- FragForward, a fragment-level model.

**Under-training.** A December audit found that the forward models and network rankers had inherited an 8-epoch recipe; longer training showed both were under-trained. The GNN trained for 24 epochs (*GNN-long*) raised same-formula reciprocal rank on held-out NP queries by +0.0260 (+0.0221..+0.0299, n = 36,113).

Two families were then *added*, not swapped in: *L768*, a 768-wide 10-layer GNN, and *FF-L24*, FragForward trained for 24 epochs. Final B's base also swaps the MLP for a 48-epoch one (*ML48*).

**Popularity key fix.** The popularity table was keyed by PubChem's standard InChIKey14 but queried with the official tautomer key, which silently zeroed the prior for tautomer-rich known answers. The fix was worth +0.0088 (+0.0061..+0.0115) on the CV main cell.

## 4. Ranker stack

*Names used below.* *A′* is the late-November list (model C, four ranker groups, the label-shift offset, a popularity key fix; 0.425). *S_g* is the stack with the 24-epoch GNN and 24-epoch network rankers (0.420), to which final A adds two forward families (0.438). *W* is final A's stack with the 48-epoch MLP (0.444) and the base list of XENC-M (0.445 with it).

Step 3 of the overview figure: one row of features per candidate, trained on out-of-fold evidence.

| item | setting |
|---|---|
| groups | LightGBM on M2 features; LightGBM on model-C features; a listwise MLP ranker on each of those two feature sets |
| seeds and blend | 3 seeds per group; blended 0.25 each by query-level z-score |
| LightGBM | rank_xendcg, 127 leaves, lr 0.03, min_data_in_leaf 200, L2 20; from a random search over 24 settings on fold 0, confirmed on 5 folds × 3 seeds |
| networks | input: quantile-normalised features plus each feature's gap to the list best; loss: the answer's softmax cross-entropy |
| network epochs | 24 instead of 8: +0.00326 (lower bound +0.00107) |
| query weights | class 1 0.15, class 2 0.45, class-3 lists 0.25, timsTOF twins 0.3 |

**Final A** is this stack with the class-1 gate: molecules with s\* ≥ 0.8 keep the list of *A′*. Against *S_g* it gained +0.00381 (+0.00243..+0.00528) on CV, +0.00064 on 1,192 external molecules, +0.00856 on MycoMSBase and +0.00201 on 500 NP-like external molecules.

## 5. XENC-M: a peak-level re-ranker

XENC-M is a small peak-level cross-encoder that re-orders the top of the ranker's list; we call each trained copy a *matcher*.

![XENC-M diagram: an input grid with the movable candidates of W's top 50 as rows and CLS, measured-peak and unmatched-peak tokens as columns, with row and column attention marked; what each token holds; and the scoring chain from embedding to the new order](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F20642732%2F5a32f2c0ac54f4e02d57492fe5ed7977%2Fxenc_m.png?generation=1797310807295868&alt=media)

*One grid per (list, spectrum): the movable candidates of W's top 50 as rows, measured and predicted-but-unmatched peaks as columns. Two axial blocks attend along rows and down columns, and the evidence term e is added to W's prior α·a; training-library structures stay pinned (pinned rows 2 and 5 are illustrative).*

**Why.** The ranker sees one summary row per candidate. Same-formula isomers differ in *which* peaks each model explains, and in whether those peaks form consistent sets.

**Premise check.** On fold 0, a simple per-peak DeepSets matcher re-ranked the lists of a stack variant (final A's stack plus ML48 as a sixth family) and gained +0.0120 (+0.0060..+0.0190). With shuffled spectra it scored −0.0052 instead, so the gain comes from reading the spectra.

**Base list and pinning.** The deployed base *W* is final A's stack with ML48 in place of the 8-epoch MLP. Rows whose structure is one of the 274,195 training-library structures keep *W*'s position, so class-1 answers cannot be displaced. The CV does the same.

**Inputs.**

- *Columns:* a CLS token, up to 64 measured peaks and 24 "predicted but unmatched" peaks (8 from each formula-vocabulary model: MLP, GNN-long, L768).
- *Peak features:* intensity and rank, m/z and loss relative to the precursor, mass defect, Fourier features, a 17-bit neutral-loss mask.
- *Per-peak evidence* of the five forward families (the 8-epoch MLP, not ML48; GNN-long; L768; FragForward; FF-L24), plus its differences to the movable-row mean, max and best-other, and to *W*'s leader.
- *Spectrum condition:* adduct, polarity and precursor m/z only.
- *Candidate summaries*, including *W*'s standardised score *a*, enter only through CLS. No molecular fingerprints: they would reveal the candidate's source.

**Architecture and score.** Two axial blocks (d = 64, 4 heads, about 0.17 M parameters). Each has row attention with learned peak-pair biases (isotopes, 17 neutral and sugar losses, complementary pairs), column attention across candidates and a feed-forward layer. There is no positional encoding over candidates, and spectra are pooled with softmax weights. The score is `logit = α_ℓ · a + e` with `α_ℓ = softplus(ρ + v · φ_ℓ)` and `φ_ℓ = (score spread, top gap, s*, peak count)`. With e ≡ 0 the list is exactly *W*.

### A real case

![A real case: the answer and the former top-1, both C17H22N2O4; the measured timsTOF spectrum with the most peaks; a heat map of per-peak evidence, answer minus former top-1, for the five forward families (blue favours the answer, red the former top-1)](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F20642732%2F60fed01f20d9b0b69adefb305c58606c%2Fexample.png?generation=1797310858222297&alt=media)

*A real CV case (fold 4, a held-out structure, three timsTOF spectra): on the spectrum with the most peaks the forward families favour the answer at m/z 136.04, 180.10, 193.06 and 273.16 and the former top-1 at the base peak 149.07; XENC-M moves the answer from 2 to 1, and with shuffled spectra it stays at 2.*

It is one random draw from the 107 CV lists that fit a fixed selection rule (among its conditions: the answer moves from *W*'s position 2 to 1 over a same-formula former top-1, and every spectrum is timsTOF). It shows inputs, not reasons: the network also sees the other spectra, the unmatched peaks and *W*'s scores. The answer is an Enveda-180 synthetic, not a natural product.

### Training and a domain guard

| item | setting |
|---|---|
| loss | weighted listwise softmax over the movable rows; fold 0 has 37,031 training lists and 4,209 nested-dev lists |
| optimiser | AdamW (lr 4e-4, weight decay 0.05), cosine schedule over 16 epochs, EMA 0.999 |
| epoch choice | nested-dev cross-entropy, with epoch 0 (the identity) eligible; the chosen epochs were 2–4 |
| data weight | Enveda-180 synthetics down-weighted from 13.5% to 5% of the loss |
| inference | the logits of 15 matchers (5 folds × 3 seeds) are averaged |

**Domain guard.** Our first deployed matcher also read instrument and collision energy. It gained +0.0056 on CV but lost 0.0079 on the timsTOF-NP cell (n = 249).

Those inputs identified timsTOF (AUC 0.994, even without the instrument one-hot), and 93% of the timsTOF training weight is Enveda-180 synthetics, where forward evidence ranks the answer first 64.7% of the time against 26.4% on timsTOF NPs. The network likely over-trusted evidence on the test domain. Dropping those inputs moved the cell to −0.0016 and the overall gain to +0.0062.

### Result

| XENC-M vs *W* (one registered reading) | Δ MRR@25 |
|---|---|
| combined estimator (CV + external) | **+0.00918** (SE 0.00128) |
| CV (every fold positive) | +0.00818 (SE 0.00140) |
| external, 1,192 molecules | +0.01427 (SE 0.00316) |
| timsTOF (CV + external) | +0.01113 (SE 0.00372) |
| timsTOF NPs (CV + MycoMSBase; MycoMSBase alone +0.0357) | +0.00443 (SE 0.00273) |
| shuffled-spectra placebo | −0.00315 |

An independent reimplementation reproduced all 718 reported quantities.

## 6. Shift corrections

κ, gate off and the offset for the formerly gated molecules are in final B only; the label-shift offset is in both finals. The orange rows of the figure in section 7 show the final-B steps.

### κ on timsTOF queries

**Why.** On fold 0, 37.6% of XENC-M's timsTOF top-1 errors (24% overall) had the evidence favouring the answer while the prior term α·a pushed a decoy up.

**Change.** On timsTOF queries the prior term is scaled by κ = 0.75: the movable rows are ordered by κ(s − e) + e, where s = α·a + e is the re-ranker's logit. κ was picked on fold 0 from {0.9, 0.75, 0.5} and then judged on unseen data.

| reading | Δ |
|---|---|
| external timsTOF (647 molecules) | +0.00523 (+0.00094..+0.01042) |
| same, test-like subset (425; molecules with only water-loss ions removed, post hoc) | +0.00370 (−0.00021..+0.00864) |
| CV folds 1–4, timsTOF | +0.00110 (−0.0004..+0.0028) |
| CV folds 1–4, overall | +0.00017 |
| natural-product veto | +0.00084 (−0.00248..+0.00411) |

### Label-shift offset for generated candidates

**Estimate.** A LightGBM classifier predicts where a list's answer sits: pool, PubChem only, generated, or nowhere. EM over the test molecules with s\* < 0.8 then estimates the test's source shares [7].

**Apply.** Generated rows move by o·T. T is the temperature of the calibrated ranker score; o is the log-ratio of the generated share to the pool + PubChem share, minus its CV reference, clipped to [−3, 0.5].

**Original validation** (dm / dpm): −0.0006 / −0.0015 at the nominal class mix, +0.0072 / +0.0113 when class 3 is unreachable, and +0.0142 (+0.0092..+0.0193) on 714 external molecules.

### Gate off

The s\* ≥ 0.8 gate was inherited from an earlier construction as a class-1 guard. Under XENC-M, class-1 answers are pinned, so the gate's class-1 value could be computed exactly. Gate off against gate on (keeping *A′*'s list), on fresh folds 1–4:

| fresh folds 1–4, vs keeping *A′*'s list | Δ |
|---|---|
| gated-in classes 2–3 (8,361 instances; ranker list without XENC-M) | +0.01374 (+0.00989..+0.01764) |
| class-1 guard, Enveda-180 view | −0.00014 (−0.00197..+0.00153) |
| class-1 guard A_x | +0.0087 (+0.0042..+0.0133) |
| measured with XENC-M on the gated-in lists | +0.01827 (+0.01438..+0.02220) |

One registered line could not be met by any construction. We re-judged it on its intent after the reading, and the record says so.

### Offset for the formerly gated molecules

Their generated rows also take min(o, 0)·T, with o still estimated on s\* < 0.8. This gained +0.00115 (+0.00032..+0.00232) on folds 1–4 in worlds with little reachable class 3, and +0.0106 (+0.0031..+0.0214) on the 132 externally gated molecules (14 up, 0 down). At the nominal mix (dm / dpm) it read −0.00018 / −0.00006.

The effect is small and depends on the world. Only final B carries it: A keeps the gate, so its gated molecules never take the offset.

## 7. Where the gains came from

![Bar chart of paired MRR@25 gains with 95% intervals for each step of the table below, in CV and external panels next to the public LB; blue bars for steps in final A's stack, orange for final B only](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F20642732%2Fa0f25d70c2d4692f3e02bc4451b86746%2Fablation.png?generation=1797311038066656&alt=media)

*Paired gains of each step on the CV and on external molecules, with 95% intervals where we have them (±1.96 SE for XENC-M), in the order of the table below; blue steps are in final A's stack, orange steps only in final B. Grey labels name the population of each reading: the final-B rows come from different populations, so their bars are not comparable with each other or with the whole-CV rows.*

CV and external deltas are against the row named. A single public step is within noise (SE ≈ 0.04).

| step | CV Δ | external Δ | public LB |
|---|---|---|---|
| library search + mass | | | 0.184 |
| + analog propagation, LightGBM, PubChem channel | | | 0.258 |
| + first forward model (MLP) | | | **0.355** |
| + GNN, popularity, FragForward, NP-likeness | | | 0.425 |
| *A′* (late November): model C, four ranker groups, label-shift offset, popularity key fix | key fix alone: +0.0088 (+0.0061..+0.0115), main cell | | 0.425 |
| *S_g*: the stack with the 24-epoch GNN and 24-epoch network rankers, before the next two families | | | 0.420 |
| **Final A** (*S_g5*): + 768-wide GNN, + 24-epoch FragForward | +0.00381 (+0.00243..+0.00528) vs *S_g* | +0.00064 (1,192 molecules); MycoMSBase +0.00856 | **0.438** |
| *W*: final A's stack with the 48-epoch MLP | | | 0.444 |
| + XENC-M | +0.00818 vs *W* | +0.01427 (1,192 molecules) | 0.445 |
| **Final B**: + CASMI 2022 library, κ, gate off, gated-in offset | section 6 | section 6 | 0.443 (each step) |

## 8. Final submissions

| | Final A (*S_g5*, hedge) | Final B (upside) |
|---|---|---|
| ranker stack | 85 features; s\* ≥ 0.8 keeps *A′*'s list | with ML48, every molecule |
| XENC-M, κ = 0.75 | – | yes |
| CASMI 2022 reference library | – | yes |
| label-shift offset | s\* < 0.8 | s\* < 0.8; min(o, 0) for the rest |
| public LB | 0.438 | 0.443 |
| private LB | 0.409 | **0.438** |

**How we chose the pair.**

- We maximised the expected max(A, B) over CV, external and public-LB-conditioned world models; no alternative pair cleared our +0.001 switching rule.
- Within the B slot, each later step (CASMI 2022 library, κ, gate off, gated-in offset) replaced its predecessor only after its own registered reading, Kaggle smoke checks and a public-LB veto line.
- A shares nothing specific to the re-ranker. In the stress case where XENC-M does not transfer at all, keeping final A in slot A had the lowest regret.

## 9. What did not work

Ideas we measured and closed, with the numbers that closed them:

| idea | measured | verdict |
|---|---|---|
| Re-ranker outputs as ranker features | CV +0.0162, but the shuffled-spectra placebo was still +0.0069; A_x −0.0166 | closed |
| Unpin weakly identified training rows | class 1 −0.035 / −0.060 | closed |
| Larger matcher (d 128 / 2 layers, d 128 / 4, d 256 / 4) | dev CE 0.7426 / 0.7434 / 0.7497 vs baseline 0.7426 | closed |
| Matcher diversity (boosting, family dropout) | CV +0.00006 / −0.0001 | closed |
| 6 seeds, or mixed sizes, per fold | −0.00009 (−0.00034..+0.00014); mixed: external timsTOF −0.0047 | closed |
| More matcher data (extra spectra; gated lists) | dev CE 0.7402 vs a registered threshold of 0.7366; CV +0.00006 | closed |
| 1024-wide forward model | five-fold dev NLL vs L768: −0.0013, −0.0054, +0.0331, +0.0091, −0.0213 (mean +0.0028, no gain) | stopped before the re-ranker reading |
| ML48 added as a sixth family | model level +0.0122 → list −0.00013 | closed |
| MIST-style formula-annotated fingerprint [5] | +0.00007 on re-ranker lists | closed |
| Test set as library (neighbour consistency) | 9 / 9 configurations negative, even with oracle neighbours | closed |
| Fingerprint → SMILES decoding (class 3; off-the-shelf MolForge decoder, research only) | top-100 hit 62% from true bits, 0.2% from predicted | closed |
| Learned stacking over ranker groups | −0.0007..+0.0003 | closed |

The 1024-wide forward model in detail:

![Dot plot of five-fold dev NLL, the 768-wide model (grey) against the 1024-wide model (violet), with the per-fold difference and the mean +0.0028 on the right](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F20642732%2F93ea82d5c80e156fe2cdf91bd9a53829%2Ffwd_width.png?generation=1797310895754986&alt=media)

*Five-fold dev NLL of the 1024-wide forward model against the 768-wide one: two folds better, one about equal, two worse; the mean difference +0.0028 is within retraining noise, so the line was closed before the re-ranker reading.*

## 10. Lessons

- **Judge at the fused list.** Model-level gains often vanished there (+0.0122 → −0.00013), and a −0.0036 dev-CE gain left CV MRR flat (+0.00006).
- **Placebos earn their keep.** A +0.016 jump that survives shuffled spectra is not evidence.
- **Keep source-identifying inputs out** of learned layers over forward evidence.
- **Check convergence before closing a line.** Inherited 8-epoch recipes hid the gains of GNN-long, FF-L24 and the 24-epoch rankers.
- **Check every join's key space.** One mismatch silently zeroed a prior.
- **Fold-0 premises overstate.** κ went from +0.0033 on fold 0 to +0.0011 on fresh folds; six seeds went from +0.0005 to −0.0001.
- **The public LB is a veto, not a ruler.** Four distinct versions all read 0.443.

## 11. Compute and inference time

- **Training:** single cloud GPUs (A40, L40, RTX 3090, RTX 4090), and an RTX 5090 from 7 December. One XENC-M matcher trains in about 12 minutes.
- **Inference:** an offline Kaggle notebook (T4, ≤ 9 h). Extrapolated from smoke runs, final A takes 4.72 h (8.2 GB peak GPU memory) and final B 3.74 h; the 15 matchers need about 1.8 s per 20 molecules on a T4.
- **Packaging:** final A embeds our package in the notebook. Final B loads it from a code dataset, because Kaggle rejects notebook sources of 1 MB or more.

## 12. External data and weights

| source | licence | use |
|---|---|---|
| competition `train.parquet` | open compilation (confirmed by the hosts) | library, labels, CV |
| COCONUT (2026-10 lite) [9] | CC0 | candidate pool |
| PubChem (CID-Mass / SMILES / InChIKey, SID-Map) [10] | public domain | candidate window, popularity (with a key-alias table derived from COCONUT and PubChem identifiers, no new data) |
| CASMI 2022 (MassIVE MSV000089239; Zenodo mirror) | spectra CC0 (mirror CC BY 4.0); the answer table states no licence, is freely available, and was used non-commercially | final B: 1,414 reference spectra and 208 pool structures; also an exam |
| RDKit NP_Score model [8] | BSD-3; trained on open data | NP-likeness |
| external set v2 (Enveda-180, MassBank 2026.11, GNPS2, MSnLib) | Enveda-180, MSnLib: CC BY 4.0; MassBank: CC BY / CC BY-SA per record; GNPS2 (9 spectra from three community-deposited libraries of type "GNPS"): CC0 by default per the GNPS documentation; the export carries no per-record licence | evaluation only |
| MycoMSBase | CC BY per record | evaluation only |
| AnalytiCon Discovery screening-library structures | no licence stated (freely downloadable); use confirmed with the hosts | evaluated (CV, non-final submissions) as extra candidates or a prior; in neither final |

GNPS licence sources: the GNPS documentation, https://ccms-ucsd.github.io/GNPSDocumentation/spectrumcuration/ ("All GNPS Reference spectra contributed directly to GNPS by default will have the CC0 license."), and the library page, https://external.gnps2.org/gnpslibrary (type "GNPS": "annotated MS/MS spectra deposited by the community that is freely available").

**NIST.** No NIST data, no proprietary instrument-vendor library and no NIST-trained weights were used. NIST-mentioning records, including GNPS-NIST14-MATCHES, were removed even from the evaluation sets.

**Weights.** Every neural network in both submissions was trained from scratch on `train.parquet`, so neither submission uses a public network checkpoint (e.g. of GrAFF-MS [4], MIST [5] or ICEBERG [6]). Model C follows a public-notebook design (FPNet) without its public weights. The only model we did not train is RDKit's NP_Score.

## 13. Code, acknowledgements and references

**Code:** https://github.com/chronoscop/Enveda-CASMI-2026.

**Acknowledgements.** Thanks to the hosts for the data, its curation and their answers on external data, and to the open resources we used: COCONUT, PubChem, CASMI 2022, MassBank, GNPS, MSnLib, MycoMSBase and RDKit.

1. CSI:FingerID: "Searching molecular structure databases with tandem mass spectra using CSI:FingerID". *PNAS*, 2015. doi:10.1073/pnas.1509788112
2. SIRIUS 4: "SIRIUS 4: a rapid tool for turning tandem mass spectra into metabolite structure information". *Nature Methods*, 2019. doi:10.1038/s41592-019-0344-8
3. MassSpecGym: "MassSpecGym: A benchmark for the discovery and identification of molecules". *NeurIPS 2024 Datasets and Benchmarks Track*. arXiv:2410.23326
4. GrAFF-MS: "Efficiently predicting high resolution mass spectra with graph neural networks". *ICML 2023* (PMLR). arXiv:2301.11419
5. MIST: "Annotating metabolite mass spectra with domain-inspired chemical formula transformers". *Nature Machine Intelligence*, 2023. doi:10.1038/s42256-023-00708-3
6. ICEBERG: "Generating molecular fragmentation graphs with autoregressive neural networks". *Analytical Chemistry*, 2024. doi:10.1021/acs.analchem.3c04654
7. Label-shift EM: "Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure". *Neural Computation*, 2002. doi:10.1162/089976602753284446
8. NP-likeness: "Natural product-likeness score and its application for prioritization of compound libraries". *J. Chem. Inf. Model.* 48, 68, 2008. doi:10.1021/ci700286x
9. COCONUT 2.0: "COCONUT 2.0: a comprehensive overhaul and curation of the collection of open natural products database". *Nucleic Acids Research*, 2025. doi:10.1093/nar/gkae1063
10. PubChem: "PubChem 2025 update". *N