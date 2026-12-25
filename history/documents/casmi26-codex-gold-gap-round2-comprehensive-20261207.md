## Executive verdict

Round 1 was architecture-rich but **distributionally naive**. The evidence narrows the problem to four facts:

1. The hidden set is small-Extract, Bruker timsTOF, plant-NP data. Orbitrap performance is mostly a useful pretraining signal, not a trustworthy LB proxy.
2. Roughly 98% of retrieval-route failures are same-formula conformational/connectivity isomers. Better mass filtering has almost no value; candidate-conditioned structural evidence does.
3. Public LB contains only about 124–130 molecules. One rank-1 change is roughly `0.008`, so most apparent public gains are statistically indistinguishable from noise.
4. The largest dependable gain comes from **full-universe retrieval recall + same-formula structural reranking + tautomer-safe portfolio construction**, not from another seed of the existing forward model.

My brutally honest forecast:

| Outcome | Expected MRR | What must happen |
|---|---:|---|
| Conservative | `0.538–0.552` | Deduplication, clean calibration, NPX, modest reranking |
| Core target | `0.552–0.568` | Retrieval recall improves, listwise peak×fragment ranker works, domain adaptation works |
| Stretch | `0.568–0.575` | At least one of transductive analogs or frozen de-novo generation rescues meaningful DB-absent molecules |

`0.560` is credible. `0.575` is not a controllable deliverable from the current evidence; it requires novel-molecule rescue that competitors have not yet demonstrated on live LB.

No shell commands or sub-agents were used.

---

# 1. Corrected Master Gap Matrix

The deltas below are forecasts relative to the `0.526` V66AG baseline, conditional on tautomer-class deduplication already being present. They are **not additive** because many levers reuse the same candidate evidence.

| Rank | Lever | Public ΔLB | Private ΔLB | Engineering | Added T4 runtime | Primary risk | Verdict |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | Official tautomer-canonical deduplication and tautomer-class scoring | `+.002–.007` | `+.002–.006` | 2h | `<2m` | Metric implementation mismatch | **DO NOW** |
| 2 | Full `PubChem ∪ COCONUT` candidate-recall expansion with no oracle slate | `+.004–.012` | `+.005–.014` | 4–6h | 30–60m | Pool noise and retrieval latency | **DO NOW** |
| 3 | Hard-negative peak×fragment listwise isomer reranker | `+.006–.018` | `+.007–.018` | 10–14h | 20–40m | Small effective training set, calibration | **DO NOW** |
| 4 | `S22-XPhys-NP`: NP-weighted, CE-aware, polarity-preserving adaptation | `+.003–.010` | `+.004–.012` | 8–12h | 30–60m | Orbitrap-to-timsTOF transfer harms performance | **DO NOW** |
| 5 | Neutral-loss/fragment-tree features, including sequential glycoside losses and RDA | `+.002–.007` | `+.003–.008` | 6–10h | 10–20m | False fragment explanations | **DO NEXT** |
| 6 | Stereo-free continuous `NPX` plus weak NPClassifier pathway prior | `+.002–.005` | `+.001–.005` | 3–4h | 5–10m | AUC 1.0 reflects easy source separation, not truth | **DO NOW, capped weight** |
| 7 | Clean Pipeline B and calibrated A+B fusion | `+.002–.006` | `+.002–.008` | 8–12h | 30–60m | Duplicates A’s errors rather than diversifying | **DO NOW, gated** |
| 8 | DreaMS frozen embeddings, spectral-analog retrieval, fingerprint probe | `+.001–.006` | `+.001–.006` | 4–6h | 10–25m | Domain mismatch and incomplete structure head | **TEST-GATED** |
| 9 | Candidate-conditioned adduct/polarity ionization model | `+.001–.004` | `+.001–.005` | 5–7h | 5–10m | BPI is confounded by concentration and recovery | **TEST-GATED** |
| 10 | Explicit ER-MS trajectory and CE-survival features | `+.001–.004` | `+.002–.005` | 3–5h | 5–10m | Collapsing spectra currently hides this signal | **TEST-GATED** |
| 11 | Test-to-test enzymatic analog proposals | `+.001–.005` | `-.002–.005` | 5–7h | 5–10m | Wrong seed propagates; family graph overfits | **TEST-GATED, candidate-only** |
| 12 | CFM-ID/ICEBERG all-polarity forward ensemble | `+.001–.004` | `+.001–.004` | 6–10h | 20–40m | Adds correlated forward error | **DO NEXT if weights work** |
| 13 | Direct MS2Prop/property/NPClassifier prediction from spectra | `+.000–.003` | `+.000–.003` | 6–10h | 5–10m | Isomers have nearly identical scalar properties | **TEST-GATED, low weight** |
| 14 | Pretrained DiffMS/MADGEN/MSNovelist candidate generator | `-.002–+.005` | `-.003–+.005` | 3–4h smoke test | 10–20m | Generated structures rarely beat DB candidates | **TEST-GATED / likely KILL** |
| 15 | Full DreaMS fine-tuning | `+.002–.010` maybe | `+.000–.010` maybe | 20–40h | 30–60m | Too expensive and unstable with 250 real NP examples | **KILL for this contest** |
| 16 | Naive Class-3 deletion simulation and extensive derivative generation | uncertain | likely near zero | days | variable | Live simulation overstated reach by ~3× | **KILL unless real-absent evidence** |
| 17 | ChEBI/LIPID MAPS/NPAtlas membership flags | possible public noise | **negative risk** | 2–4h | small | Membership correlates with holdout source, not truth | **KILL** |
| 18 | Tighter mass filtering below 5 ppm | `≈0` | `≈0` | hours | small | 99% already inside 5 ppm | **KILL** |
| 19 | More random seeds of `S20-XPhys-Fwd384` | `+.000–.002` | `+.000–.002` | moderate | 20–30m | Same error structure | **KILL as strategy** |
| 20 | Continued public-LB hill climbing | possibly positive | negative risk | all remaining time | none | `124` molecules and 69% private | **KILL** |

The expected non-overlapping core is approximately `+.026–.042`, yielding `0.552–0.568`. Reaching `0.575` requires an additional, evidence-producing rescue of structures absent from the DB candidate universe.

### Dimension 1: Synthetic vs plant-NP domain shift

The raw arithmetic needs one correction: `1,153,785 / 2,539,608 = 45.4%` of rows, not 67%. The listed NP-rich libraries contribute roughly 54.5% of rows. The 67% figure may have come from molecule-balanced sampling or effective loss weighting, but it should not be described as raw row share. Audit the exact sampler distribution before quoting it.

The strategic implication remains correct: **uniform optimization is wrong**, but `enveda-180` should not be removed. It supplies useful general fragmentation, adduct, and small-molecule chemistry. Use a two-stage curriculum:

- Pretrain broadly, with source weights targeting perhaps `20% enveda-180`, `20% real Enveda NP`, `60% external natural-product spectra`, tempered by square-root importance weighting.
- Fine-tune on real Enveda NP/timsTOF data with 10–20% synthetic replay. The 250-molecule NP set alone is too small for full retraining.
- Treat instrument, acquisition energy, adduct, structure prior, and source as separate distributions. Hard upsampling Orbitrap spectra does not make them timsTOF spectra.
- Preserve positive and negative spectra separately; collapse CE only after explicitly encoding the energy trajectory.

`NPX` is best viewed as a **structure-side prior**:

- Strip stereochemistry and stereochemistry-dependent descriptors.
- Train on source-held-out and scaffold-held-out splits, not random rows.
- An AUC of 1.0 is not strong evidence of hidden utility because synthetic and NP structure spaces are trivially separable. The `+0.004` live result is the useful evidence.
- Interact it with V66AG’s existing `bio_prior`, `E180X`, and PubChem popularity through a small candidate-level meta-model. If NPX and E180X have correlation above roughly `0.7`, keep one or constrain their weights rather than double-counting.
- Clip PubChem popularity. A high publication count is not evidence that an unseen plant molecule is present.
- Use NPClassifier pathway as a weak continuous interaction feature. Its categories are broad enough that they can rank aglycones and glycosides similarly.

MS2Prop-style prediction should not be expected to solve same-formula isomerism. It predicts largely smooth molecular properties, and constitutional isomers often have nearly identical TPSA, LogP, and Fsp³. It can help glycoside/aglycone or acid/ester gating, but direct MS2-to-property matching is unlikely to produce the missing `0.02–0.03`.

### Dimension 2: Physical signals

The test data make explicit ER-MS modeling feasible, but BPI needs careful treatment.

| Signal | Real information | Safe use | Trap |
|---|---|---|---|
| Polarity/adduct identity | Ionization pathway and neutral-mass reconstruction | Multi-label candidate likelihood; paired pos/neg mass agreement | Missing polarity reflects acquisition, not chemical absence |
| `log(BPI_pos/BPI_neg)` | Relative positive/negative ionizability | Weak candidate feature after clipping | Concentration, recovery, and ion suppression |
| `[M+Na]+`, formate, chloride | Oxygen-rich/polyether and acid chemistry | Candidate-specific rare-adduct likelihood | Only about 5% of spectra use non-protonated adducts |
| `BPI_60/BPI_20` | Energy survival/fragmentation trajectory | Learned ER curve and precursor-survival residual | BPI reflects whichever fragment dominates |
| CE-specific peaks | Connectivity, sequential losses, RDA evidence | Per-spectrum forward matching and trajectory loss | Averaging CEs destroys the signal |
| Neutral-loss graph | Sugar/ester cascades and ring substructures | Candidate-conditioned fragment-tree features | Hardcoded rules create false positives |

Adduct modeling should decompose the event:

```text
P(observed polarity, adduct | candidate, acquisition)
= P(acquisition polarity)
  × P(ionization | structure, polarity)
  × P(adduct form | ionized structure)
```

Do not treat “no negative spectrum” as evidence that a candidate cannot ionize negatively. The 276 positive-only molecules were sampled that way by the experiment.

For ER-MS, model all `20/40/60 eV` spectra and the combined-energy acquisition as separate observations. Predict candidate-specific intensity trajectories and compare:

- precursor survival;
- appearance/disappearance of diagnostic fragments;
- neutral-loss survival curves;
- cosine/entropy changes between energy levels.

For NP fragmentation, prioritize exact neutral losses such as hexose `162.0528`, deoxyhexose `146.0579`, pentose `132.0423`, glucuronic acid `176.0321`, water, and common acyl losses. Sequential glycoside cascades matter especially above `MW 450`. RDA and fragment-subformula trees are valuable, but they should augment a learned residual model, not override it with a rule-only scorer.

### Dimension 3: Orthogonal paradigms

| Paradigm | Assessment |
|---|---|
| DreaMS frozen/light adaptation | Useful as a second spectral representation and analog retriever. Full fine-tuning is not feasible at priority. The encoder is roughly 116M parameters; the “201M” figure refers to the DreaMS Atlas network of spectra, not 201M training spectra or parameters. |
| `S22-XPhys-NP` | Core upgrade: NP-weighted, polarity-preserving, CE-aware, ER-MS and neutral-loss aware. |
| Peak×fragment candidate-set transformer | Highest-upside orthogonal model. Needs exact peak-to-fragment matching, predicted intensity residual, neutral-loss graph, and hard same-formula negatives. |
| CFM-ID/ICEBERG | Worth using as a forward ensemble if all-polarity inference is reproducible offline. Do not expect it to replace the candidate ranker. |
| DiffMS/MADGEN/MSNovelist | Low expected value in seven days. De-novo candidates usually have poor exact-connectivity precision and must beat thousands of DB candidates. |
| Another Fwd384 seed | Not orthogonal. KILL. |

The alleged Phase-2 `iso` head failure is consistent with feeding aggregate candidate features rather than localized evidence. The replacement should expose a literal `peak × fragment` matrix, predicted intensity for every observed peak, unmatched observed-peak penalty, and neutral-loss alignment. Train listwise over hard same-formula candidates, with scaffold-grouped molecule splits. Easy negatives teach almost nothing.

### Dimension 4: Transductive networking

Test networking is legitimate only as a **candidate-proposal and weak-evidence mechanism**. It should never directly transplant a neighbor’s rank.

Use one-hop propagation from high-confidence seeds:

- Seed only when rank-1 posterior is high, for example `p > 0.80`, and the margin over rank 2 is large.
- Require a spectrum edge plus an exact transformation mass within tolerance.
- Common transformations include hydroxylation, methylation, prenylation, glycosylation, glucuronidation, sulfation, and acetylation.
- Propose `A ± Δm` as a candidate for `B`, then rescore it with `S22`, the listwise ranker, formula agreement, and NP prior.
- Never propagate from a generated candidate in a second hop.
- Do not propagate across conflicting parents or family components.
- A candidate generated by propagation must earn its slot through the ordinary calibrated posterior.

Validate this with extract-family/scaffold-held-out folds. If it does not improve both mean and worst-fold MRR, remove it. A wrong seed can fill several slots in a related molecule and destroy an entire biosynthetic family.

### Dimension 5: Tautomer-safe Top-25 portfolio

The official metric performs RDKit tautomer canonicalization and compares the first InChIKey block, so stereochemistry and tautomer form are not scored separately ([official evaluation](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)).

Implement:

```text
class_key(candidate) = IK14(TautomerCanonicalize(parse(candidate)))
```

Use the exact pinned RDKit behavior from the official metric notebook, not a loosely similar local canonicalizer. Remove invalid structures, deduplicate classes, and fill all 25 slots with valid fallback candidates.

Tautomer aggregation should distinguish the two sources of uncertainty:

- Within one scoring route, take the maximum score over tautomer forms.
- Across genuinely independent retrieval/forward routes, use noisy-OR or learned fusion, then take the class maximum.

Noisy-OR across CE spectra or tautomers is dangerous because those observations are highly correlated. A candidate-set model predicting the class directly is preferable.

The exact expected-MRR objective is simpler than “submodular allocation” when candidate truth is mutually exclusive: with calibrated probabilities, ranking descending `p(c)` maximizes expected reciprocal rank. Cluster diversification is a robustness correction for miscalibration.

Practical rank-2–5 policy:

- If the top candidate has high posterior and the top two/three are close isomers of the same hypothesis, stacking them is appropriate.
- If the best candidate has low confidence and a second scaffold/formula carries meaningful probability mass, place its best representative by rank 2–4.
- Do not impose a universal “maximum N isomers” rule. Use a cluster cap only when posterior mass is spread across hypotheses.
- Avoid filling ranks 2–5 with a family that has low total probability merely because its members are structurally similar.

Score sensitivity explains why public tuning is misleading:

- Public, `n≈124`: rank-1 flip `≈0.008`; zero-to-rank-2 `≈0.004`.
- Private, `n≈276`: rank-1 flip `≈0.0036`.

A public gain of `0.004` can literally be one molecule changing from rank 2 to rank 1.

### Dimension 6: Patch A vs clean B

The recommendation is **not a full greenfield rebuild**. Build `A+` as the score anchor, then a clean, modular `B` that reuses validated S19/S20 components but excludes opaque public-hillclimb heuristics. Full independence should come from different evidence and ranking, not from retraining every backbone from scratch.

`Pipeline B`:

```text
Test spectra → adduct/formula hypotheses
→ full PubChem ∪ COCONUT retrieval
→ S19-H1P top-100 plus DreaMS analog candidates
→ tautomer deduplication
→ S22-XPhys-NP forward residuals
→ peak×fragment listwise reranker
→ NPX + pathway + ionization/ER-MS
→ calibrated tautomer-class posterior
→ Top-25 portfolio
```

`A+B` fusion should operate on candidate classes, using A and B ranks, scores, agreement, and candidate-source indicators. Do not trust V66AG’s opaque raw scores directly; use rank priors or calibrate them on timsTOF folds.

### Dimension 7: Validation

`CV-v4` must be a dashboard, not one scalar:

| Axis | Purpose |
|---|---|
| Real Enveda NP, timsTOF, molecule-grouped | Primary hidden-domain proxy |
| Enveda-180 timsTOF heldout structures | Instrument-matched but synthetic stress test |
| External plant NP Orbitrap/QTOF, scaffold-held-out | Chemistry transfer only |
| PubChem ∪ COCONUT full retrieval, no oracle slate | True end-to-end candidate recall |
| Real DB-absent molecules | Novel-structure capability; no fake delete simulation |
| Public 124–130 molecules | Final sanity check only |
| Formula-isomer subsets | Directly measure the dominant failure mode |

Track MRR@25, candidate Recall@25/@100/@300, same-formula conditional rank, formula top-1/top-3, zero-rate, rank-1 precision, cluster calibration, and worst-source-fold performance.

Mandatory gates:

- A gain needs at least `+.004` paired MRR on the real timsTOF proxy and no source/scaffold fold worse than `-.005`.
- Public-only gains are ignored unless supported by timsTOF CV.
- Candidate generation must be compared on the full no-oracle universe.
- No model may rely on hard DB-membership flags, public molecule IDs, or spectrum-level random splits.
- Orbitrap improvements cannot select the final submission without timsTOF evidence.

---

# 2. What changed between Round 1 and Round 2

| Round 1 framing | Round 2 correction |
|---|---|
| Ingest Enveda-180 as a new NP library | It is already in train and is synthetic; treat it as a general-chemistry/replay corpus, not an NP source |
| Uniform training is acceptable once all data are present | It is distributionally wrong; use instrument-aware and NP-weighted training |
| `Enveda-180` dominates 67% of rows | Raw rows are 45.4%; verify whether 67% was sampler/loss weighting |
| `S20` runtime is around 1.5–2.5h | Measured forward inference is much cheaper; full clean pipeline still needs profiling but comfortably fits the T4 limit |
| Tight mass windows are a major optimization lever | Mass is already highly accurate; stop spending time there |
| Curated NP databases may add missing coverage | They added zero coverage beyond PubChem ∪ COCONUT and membership flags hurt LB |
| Class-3 generators can expand reach substantially | Real live evidence is near zero; fake deletion overstated reach by about 3× |
| Non-structural similarity is a useful primary score | It plateaus; connectivity-aware fragment matching is where isomer gains are |
| NPX may be a major structural breakthrough | It is a real but modest prior, approximately `+0.004` live in existing work |
| Orbitrap validation is a reasonable proxy | It can guide chemistry but is not a hidden timsTOF proxy |
| Public LB is a useful iterative selector | It is too small; hill climbing creates private shake-up risk |
| Tautomer/InChIKey handling is a minor formatting issue | It is a slot-allocation and scoring-critical issue |
| BPI is unavailable/noisy metadata | It is fully present and informative, but absolute intensity is confounded |
| DreaMS can be fully fine-tuned as a new backbone | Use frozen representations or a light probe; full fine-tuning is not worth the schedule |
| Another Fwd384 seed is an orthogonal addition | It is mostly correlated; peak×fragment ranking is the useful orthogonal model |
| A clean rebuild may be the safest path | Build a clean challenger, but keep A+ as a score anchor and submission hedge |

One additional correction: the “201M real spectra” shorthand for DreaMS is misleading. The published DreaMS work describes self-supervised pretraining over millions of spectra and a 201M-spectrum Atlas; the encoder itself is approximately 116M parameters ([DreaMS paper](https://www.nature.com/articles/s41587-025-02663-3)). This does not make it less useful, but it changes the expected fine-tuning cost.

---

# 3. Architecture decision

**Decision: A+ primary, clean B challenger, A+B fused submission.**

| Path | Advantage | Weakness | Expected result |
|---|---|---|---|
| A+: patch V66AG | Preserves existing `0.526`, lowest integration risk | Inherits public-overfit heuristics | `0.548–0.565` |
| Pure clean B | Independent errors, strongest private hedge | High engineering risk with only days remaining | `0.540–0.566` |
| A+B fusion | Combines candidate coverage and ranking diversity | Correlated backbones may undermine independence | `0.552–0.570` |

Do not attempt to make B independent by retraining every component. Make it independent in **candidate source, spectral representation, hard-negative construction, and final ranking**.

Exact T4 budget for the final notebook:

| Stage | Target |
|---|---:|
| Load/parse 1,213 spectra and group 400 molecules | 5–10m |
| Adduct/formula and full retrieval | 25–45m |
| S19-H1P embeddings/retrieval | 15–25m |
| S22-XPhys-NP forward scoring | 30–60m |
| Peak×fragment listwise ranker | 15–30m |
| DreaMS frozen embeddings/analogs | 10–25m |
| NPX/NPClassifier/descriptors | 5–15m |
| Networking and analog proposals | 5–10m |
| Fusion, tautomer deduplication, Top-25 construction | 5–10m |
| Fallbacks and output validation | 5m |
| **Expected total** | **2–4h** |
| **Internal warning threshold** | **5.5h** |
| **Hard abort/nonessential-module cutoff** | **6.5h** |
| **External limit** | **7.0h**, with the remaining margin reserved for Kaggle overhead |

All pretrained weights and caches must be attached as offline Kaggle datasets. Internet is disabled during scoring. A fresh notebook must run without hidden local artifacts.

---

# 4. Refined 7-day master roadmap

Today is also the competition entry/team-merger deadline. Confirm rule acceptance immediately.

| Date | Deliverable | Quantitative Go/No-Go |
|---|---|---|
| **Dec 7** | Freeze `A0=0.526`; audit V66AG; implement official tautomer key; build CV-v4 dashboard; measure full candidate recall | Gate: exactly 400 IDs; 25 valid unique tautomer classes per molecule; candidate Recall@100 improves on real-tims proxy; baseline T4 profile established |
| **Dec 8** | Build full `PubChem ∪ COCONUT` candidate pool; train stereo-free NPX; start `S22-XPhys-NP` source-weighted fine-tune | Gate: NPX adds `≥.002` candidate-level paired MRR; retrieval lower bound improves without oracle filtering; no source fold worse than `-.005` |
| **Dec 9** | Finish S22 CE/polarity adaptation; implement hard same-formula negatives; train peak×fragment listwise ranker | Gate: same-formula MRR improves `≥.008` or top-1 by `≥5` percentage points over pairwise ranker; no formula-recall regression |
| **Dec 10** | Add neutral-loss/glycoside/RDA and ER-MS features; smoke-test DreaMS analog retrieval and one alternative forward model | Gate: combined physics gain `≥.003` on tims proxy; DreaMS adds candidate recall or `≥.003` MRR; remove any module that only improves Orbitrap |
| **Dec 11** | Assemble clean B; implement A+B rank fusion; test one-hop analog proposals and NPX interaction calibration | Gate: B within `.008` of A+ on real-tims CV; A+B improves `≥.004` over best single; transduction has positive worst-family result |
| **Dec 12** | Full ablation, calibration, bootstrap, DB-absent evaluation, package offline notebook | Gate: three configurations produce valid 400×25 outputs; full T4 runtime under 6h; A+B and B pass all dashboards |
| **Dec 13** | Freeze code; reproduce from a fresh offline kernel; run fallback and malformed-candidate stress tests | Gate: deterministic CSV, no invalid SMILES, no duplicate classes, no missing IDs; no development after this point except critical bug fixes |
| **Dec 14** | Run final notebook with 8–12h margin and submit | Gate: submission #1 A+B; submission #2 pure B unless B failed its gate, in which case use frozen A+ |

The final portfolio should be:

- **Submission 1:** `A+B`, provided it beats A+ and B on the real timsTOF proxy and no major axis regresses.
- **Submission 2:** `Pure B`, provided it remains within about `.008–.010` of A+ on timsTOF and is better on DB-absent molecules or worst-family stability.
- **Fallback:** `A+` if B is technically incomplete or materially weaker. Do not submit an unfinished clean pipeline merely for conceptual diversity.

### Final anti-shakeup contract

The private selection rule is:

1. Prefer stable performance across real-tims folds over the highest public score.
2. Reject any gain driven by public molecules, hard membership flags, or candidate IDs.
3. Prefer a model with better DB-absent and worst-family performance even if it is slightly lower on public LB.
4. Require the two final submissions to differ in candidate generation or ranking failure modes, not merely random seed.
5. Verify tautomer deduplication, exact 400-ID coverage, 25 valid guesses, and offline execution.
6. Stop public-LB iteration once the final two candidates are chosen.

The highest-value immediate sequence is therefore: **accept rules, implement the official metric key, measure full candidate recall, then train the same-formula structural reranker**. Those steps attack the actual failure mode and protect the final run from the 69% private shake-up.