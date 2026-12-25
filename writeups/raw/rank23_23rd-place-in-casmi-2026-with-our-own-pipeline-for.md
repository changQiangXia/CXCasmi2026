<!-- rank: 23 | team: N | url: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/23rd-place-in-casmi-2026-with-our-own-pipeline-for -->
# 23rd place in CASMI 2026 with our own pipeline for retrieving and ranking

Our final score on the private leaderboard was **0.433 MRR@25**. Our best submission, **comb3**, scored **0.488 on the public leaderboard and 0.442 on the private leaderboard**. Had we selected it for final scoring, we would have finished **16th**.

## How comb3 works

We built each candidate list from four pools and trained our own models to rank the structures. FPNet scored candidates using molecular fingerprints. GLACIER compared each isomer’s predicted spectrum with the measured spectrum. Rank25 E1 supplied features to an ensemble of CatBoost and LightGBM models.

**H1** protected the top-ranked candidate when a misleading spectral library match might otherwise have displaced it. A separate ranker, **fc8**, scored the structures we generated. **P3** could insert up to four of them at ranks 2–5 while keeping the top candidate in place.

On the **244** held-out lists where the correct structure was missing from our catalog, P3 raised **Recall@25 from 23.77% to 55.74%**.

## Mass-based retrieval and candidate selection

We estimated each molecule’s neutral mass using the precursor m/z and adduct from the available spectra. Our initial mass window was ±10 ppm, with a minimum tolerance of 2 mDa and extra room for rounded m/z values. We widened the window when a curated pool returned too few distinct candidates.

| Pool | Candidate source | Maximum number of candidates |
|---|---|---:|
| R | Structures with measured spectra in our library | 25 |
| N | COCONUT and a second collection of natural products | 25 |
| T | The remaining entries in our curated structure database | 20 |
| W | A broader catalog with 97.6 million entries for known structures | 50 |

We used CatBoost models to rank candidates within each curated pool. A LightGBM filter selected 50 candidates from the broader catalog.

To merge the pools, we added the standardized scores for molecular fingerprint matches and nearest-neighbor spectral matches. The combined score determined which pool got the next slot. We filled that slot with the next candidate from the selected pool. This preserved the order within each pool while giving strong candidates from any source a chance to rank near the top. The merged list contained up to 120 structures.

## Three ways to score a candidate

In comb3, we kept the names **FPNet** and **GLACIER**. We made substantial changes to both publicly available architectures and trained our own versions using the same fixed five-fold split.

| Model | Input → output | Role in the pipeline |
|---|---|---|
| **FPNet** (33.1 million parameters) | Measured spectra → one logit for each of 10,408 molecular fingerprint bits | Quickly scores structures within the mass window and supplies features to the pool rankers |
| **GLACIER** (11.0 million parameters) | Candidate’s molecular graph and acquisition conditions → predicted spectrum | Compares fragmentation patterns among candidates with the same molecular formula in the top 100 |
| **Rank25 E1** (5.0 million parameters) | Measured peaks and candidate’s molecular graph → match score | Supplies features for the final reranker and for scoring generated structures |

**FPNet** uses a transformer to encode spectral peaks and combines information across measurements. The retrieval score is the dot product of the predicted logits and the candidate’s binary molecular fingerprint. It was fast enough to compute for thousands of candidates per molecule. For training, we paired each correct structure with a mix of hard negatives and randomly sampled negatives from the candidate lists. Auxiliary losses trained the model to predict individual fingerprint bits and the number of atoms of each element.

**GLACIER** predicts a spectrum from a proposed structure and the acquisition conditions. We used cosine similarity to compare the prediction with the measured spectrum. We grouped the top 100 candidates by molecular formula. Within each group, we combined standardized scores for spectral similarity and original rank. Candidates could move only among the positions their group already occupied.

**Rank25 E1** jointly encodes the spectrum and the candidate’s molecular graph. We trained it on lists containing hard negatives from the retrieval stage. It gave us an additional measure of how well each structure matched the spectrum.

Our final reranker, **NB1**, combined nine CatBoost configurations and four LightGBM configurations. We trained these models on out-of-fold candidate lists. At inference time, we averaged the scores from the five models in each configuration, one per fold, then took a weighted sum of those averages. Features included mass error, model scores, similarity to library spectra, pool membership, and measures of how extensively each structure was documented in PubChem. Some configurations also used E1 features.

For the ranker that scored generated structures, we built an auxiliary list using a second cross-encoder, v5. This gave the ranker the same type of input it had seen during training. NB1 determined the main ranking.

## Two rules that improved our score

### H1 protects the top candidate when it has a clear lead

A strong match to a measured spectrum in the library could change the order set by the reranker. To qualify for promotion, the best library match had to be in the top three and have a cosine similarity of at least **0.90**. H1 blocked the promotion if the top candidate’s lead over that match exceeded **one standard deviation** of the reranker scores on that list.

In one held-out example, a competing candidate’s library spectrum had a cosine similarity of **0.936** to the query spectrum. The reranker had placed the correct structure first, about **6.3 standard deviations** ahead of that candidate. H1 kept the correct structure in first place.

Across the 4,999 lists in our main validation subset, the rule saved 22 correct top predictions and cost us none. The results were less clear on the 516 lists with reference spectra available. The estimated change in MRR was −0.0029, and the interval included zero.

### P3 recovers structures that standard retrieval misses

Early in the pipeline, we added candidates from virtual pools of natural products and modified structures on the shortlist. At a later stage, we pooled candidates from three generators. **A9** swapped fragments. **A21b** extended a fragment of a retrieved structure with a compatible synthon. **A22b** found pairs of synthons that matched a target formula without relying on a retrieved structure.

We scored proposals from all three generators with **fc8**, a separate LightGBM ranker. Its features described each candidate and the gaps between its scores and those of structures already on the list.

**P3** ran on lists where no library match scored **0.80** or higher. We used fc8 to score both the generated structures and the top candidate on the auxiliary list, putting them on the same scale. Up to four distinct candidates that outscored the auxiliary list’s top candidate could take positions **2–5**. We kept the top candidate on the main list in first place, removed duplicates, and trimmed the list to 25 entries.

For one held-out molecule missing from our catalog, three generated candidates cleared the threshold. The correct structure landed in fourth place, raising its reciprocal rank **from 0 to 0.25**. Inserting a new candidate can also push a correct answer off the list.

## What the ablations showed

We spent a lot of time up front splitting the data into **five folds grouped by the structure key** used by the competition scorer. We kept that split fixed for our main models throughout the competition. We added new data only to the training portion of each fold. That let us compare model versions on the same validation molecules.

In our main validation setup, we removed each held-out molecule’s spectra from both the training data and the spectral search index. The corresponding structure was still eligible for retrieval if it appeared in our databases.

The table shows paired out-of-fold comparisons of fixed configurations. The intervals reflect variation across the molecules in each comparison. Reusing the same folds throughout development introduced additional uncertainty from model selection.

| Change from S0137 (0.8551 MRR@25 with the baseline library boost and H1 off) | Δ MRR@25 on the main validation subset (n = 4,999) | Paired 95% interval | Folds with gains |
|---|---:|---:|---:|
| H1 only | +0.0022 | [+0.0014, +0.0032] | 5/5 |
| P3 only | +0.0065 | [+0.0049, +0.0081] | 5/5 |
| **H1 + P3** | **+0.0087** | **[+0.0069, +0.0106]** | **5/5** |

When we evaluated comb3 stage by stage, the merged list scored **0.6560** MRR. Using GLACIER to rerank candidates within each molecular formula group raised MRR to **0.7929**. The trained reranker reached **0.8588** before we applied any rules. The full comb3 pipeline scored **0.8638**.

Two factors complicate the comparison with **0.442 on the private leaderboard**. Our cross-validation data included spectra from several instruments, while all the private test spectra came from timsTOF instruments. We also don’t know how often the correct structure was missing from our catalog on the private test set. On the main validation subset, it was missing in **244 of 4,999** cases (**4.9%**).

On the main validation subset, P3 brought **80** correct structures into the top 25 and pushed **one** out. On the **244** lists where the correct structure was missing from our catalog, Recall@25 rose **from 23.77% to 55.74%**. When the correct structure was in the catalog, P3 alone lowered MRR by **0.0004**. Combining it with H1 gave us a net gain of **0.0018** on that subset.

On the private leaderboard, the two rules together raised our score **from 0.433 to 0.442**. We measured their individual effects only in the offline ablations.

## Why we picked the weaker submission

The next build introduced two more rules that could change the top prediction. **A-T** considered formula consistency, mass agreement, and how well documented each candidate was. Among structures with the same formula, this could favor a well-known isomer over the correct but less extensively documented structure. **C-T** promoted a generated candidate to first place if it outscored the top candidate on the auxiliary list by more than 2.0. We also changed the order in which we processed molecules when merging candidates.

| Build | Change | Public | Private |
|---|---|---:|---:|
| Baseline (S0137) | NB1, with candidates near the bottom of the list reordered by mass error | 0.486 | 0.433 |
| **comb3 (S0147)** | **H1 and P3** | **0.488** | **0.442** |
| UP1 (S0149) | A-T, C-T, and a new processing order for the merge step | 0.488 | 0.433 |
| RT (S0153) | Fingerprint caching and adaptive time limits for additional candidate generators | 0.488 | 0.433 |
| Rerun (S0155) | Same code as RT | 0.488 | 0.433 |

The later rules looked promising on validation lists where we had deliberately excluded the correct structure from retrieval. When the initial search couldn’t find the answer, generated candidates had more opportunities to improve the ranking.

The balance of gains and losses shifted when the correct structure was in the catalog. We replayed A-T and C-T exactly as submitted on **4,755** such lists. The rules moved **4** correct answers into first place and knocked **16** correct answers out of first place. MRR fell by **0.0011** on that subset.

We also underestimated how much the rules’ trigger rates varied across datasets. A-T’s criterion for natural product likeness was met on **9 of 400** lists in the visible validation run, **717 of 4,755** lists with the answer in the catalog, and **220 of 246** lists in the timsTOF natural products subset. A-T reordered candidates 648 times on lists with the answer in the catalog. Only 17 of those changes affected first place.

On the 246-molecule timsTOF subset, the later rules gave us three additional correct top predictions. By then, we had already used that same subset repeatedly to select those rules.

We chose RT because of that small gain and the weight our composite metric gave to lists where we had masked the correct answer. Once Kaggle revealed the private leaderboard, we saw that the changes taken together had lowered our score. We still don’t know the class proportions on the hidden test set, how often the rules fired there, or how much A-T and C-T each contributed.

**P.S.** While we were identifying molecules from mass spectra, Opus 5.5 would occasionally decide we were developing chemical weapons. It would then suggest switching to an older model or rephrasing the prompt.