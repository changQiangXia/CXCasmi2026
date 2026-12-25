## Strategic verdict

I would stop treating `Fwd384`, `S19-H1P`, and threshold tuning as the main problem. The public evidence says V66AG is now **two coupled bottlenecks**:

1. **Candidate admission:** the truth never enters the production candidate set.
2. **Candidate allocation:** when the truth is present, same-formula isomers are ranked badly.

Your current CV only measures allocation because the truth is preloaded into the 25-candidate slate. That is why `0.93` can coexist with `0.526`.

The highest-EV portfolio is:

```text
complete legal spectral libraries
        +
formula/adduct-calibrated expanded structure retrieval
        +
Fwd384/S19 rescoring over the rescued candidates
        +
realistic full-rank listwise uncaging
        +
biosynthetic analog generation for Class 3
```

A larger Fwd architecture is not the next move. A from-scratch de novo model is not a seven-day bet.

I would target a robust private score of approximately **0.555–0.562**. Reaching public `0.575` is possible only if one additional discrete source—most likely an external spectral library or a substantially better structure catalogue—matches several public queries. Chasing the two leaders directly is lower EV than securing Gold.

---

# 1. Quantitative Gold-gap budget

Assuming approximately 400 test molecules, Public = 124 and Private = 276:

- Target `0.526 → 0.560`, `Δ = +0.034`, is **13.6 rank-1-equivalent units over 400**, or **4.22 over the Public 124**.
- A rank-10 truth promoted to rank 1 contributes `0.9/124 = 0.00726` publicly, or `0.9/400 = 0.00225` over the full test set.
- Moving a truth from rank 25 or from “absent” to rank 1 contributes approximately `0.0081` publicly.
- The current `0.526 → 0.540` Gold-cutoff gap is only `0.014 × 124 = 1.74` rank-1-equivalent queries.
- The leader’s `0.575 - 0.526 = 0.049` gap is only **6.08 public rank-1-equivalent units**.
- The `0.575` leader versus `0.561` third place is **1.74 public units**, roughly two high-value rescues.

That does not mean these scores are noise—two independent teams tied at `0.575` strongly suggests a repeatable capability. It does mean the winning capability may be surprisingly discrete: a few exact library matches, a handful of recovered isomers, or several analog rescues.

### Realistic full-LB budget

These are estimated effects on the complete hidden test set, not on the easy CV slate.

| Lever | Mechanism | Central `Δ LB` | Plausible range | Risk | T4 inference |
|---|---|---:|---:|---|---:|
| H5 external spectral libraries | More true Class-1 candidates and exact rank-1 hits | +0.006 | +0.003 to +0.010 | Low–medium | 0.2–0.8 h |
| H1 expanded retrieval | Recover Class-2 structures missing from the 759k/V66AG pool | +0.010 | +0.005 to +0.014 | Medium | 0.5–1.5 h |
| H4 full-rank uncaging | Move admitted isomers from ranks 5–25 to 1–3 | +0.015 | +0.008 to +0.020 | High | 1.0–2.5 h |
| H3 biosynthetic analogs | Recover some Class-3 molecules absent from every structure DB | +0.008 | +0.003 to +0.012 | High | 0.3–1.0 h |
| Formula/adduct calibration and score fusion | Prevent true candidates from being excluded and stabilize fusion | +0.003 | +0.001 to +0.004 | Medium | <0.2 h |

The gross central estimate is about `+0.042`. These levers overlap because the same query can be rescued by multiple changes. After a realistic 20–30% overlap discount, the net is approximately **+0.029 to +0.034**. That is enough for `0.555–0.560`, but not if you implement only one large model change.

### Why the leaders can be at `0.575`

Without inspecting their solutions, the most likely reconstructions are:

1. A more complete external spectral library, especially Enveda-180 and recent GNPS/MoNA/MassBank/MSnLib data.
2. A different structure candidate universe, not merely a better score on V66AG’s Top 25.
3. Full-list reranking with an external pretrained model rather than a guarded Rank-1 patch.
4. A small number of biosynthetic analog or de novo rescues, concentrated in a public test set of only 124 molecules.

The `0.550–0.553` cluster is likely an expanded-retrieval plus learned-reranker regime. The two leaders at `0.575` probably add one more discrete source, not another `0.006` hyperparameter improvement. The fact that Alex Chilton ran 230 submissions and 79 one-knob arms without passing `0.526` makes V66AG tuning an implausible explanation.

The private split is the dangerous part. If Private is enriched in Class 2/3 as suspected, a public score driven mainly by exact Class-1 library overlap may regress badly. Your final system should be selected on a private-weighted, Class-2/3-weighted benchmark.

---

# 2. True bottleneck diagnosis

## H5 — External spectral library expansion is the fastest lever, but not automatically “free”

This should be done immediately. It has the shortest path from data ingestion to an LB effect and could explain the tied leaders.

Build one normalized Class-1 library:

```text
train.parquet references
Enveda-180
latest MassBank EU/US
MoNA
GNPS2 / MSnLib
GNPS-NIST14-MATCHES only as host-approved
```

Normalize:

- neutral monoisotopic mass and all supported adducts;
- positive and negative polarity;
- collision energy;
- instrument type;
- canonical InChIKey/SMILES;
- reference annotation quality and source.

Apply the measured timsTOF corrections before matching:

- `[M+H]+`: subtract approximately `0.720 mDa` from the observed precursor error.
- `[M-H]-`: subtract approximately `0.264 mDa`.

Then use several complementary spectral criteria:

- entropy or modified cosine;
- neutral-loss cosine;
- precursor mass consistency;
- cross-CE consensus;
- multiple-source agreement;
- isotope consistency where available.

The important discipline is that an exact library hit should **not automatically lock rank 1**. Calibrate the hit threshold against decoy compounds and mass-shifted decoys. A false lock can turn a correct rank 1 into a wrong rank 1 and destroy `0.5–1.0` reciprocal-rank units for that query.

My estimate is `+0.003–0.010` globally, with a possible larger upside if Enveda-180 has substantial direct test overlap. It will not reach `0.575` by itself unless several test compounds are literal library matches.

Priority: **execute today**.

---

## H1 — Yes, break the `v1 + FPNet → Top 25` cage

This is the main structural hypothesis.

Use two separate candidate sources:

### Candidate source A: expanded structure catalogue

Merge and deduplicate:

```text
existing unified_pool 759k
PubChem Bioactive 18M subset
COCONUT 2.0
LOTUS
NPAtlas
ChEBI
LIPID MAPS
MassSpecGym structures, where applicable
```

Deduplicate carefully by canonical connectivity and retain:

- neutral exact mass;
- molecular formula;
- source membership;
- natural-product flags;
- canonical structure;
- full stereochemistry;
- compact first-stage fingerprints.

### Candidate source B: learned retrieval

Use:

- the existing `v1`/FPNet candidate pool;
- `S19-H1P` Multi-FP retrieval;
- union-based rather than replacement-based retrieval;
- `DreaMS`, FLARE, ICEBERG/GLACIER only if you have a validated query-to-structure bridge.

A spectral embedding model is not automatically a molecule retriever. `DreaMS` and FLARE can help score or cluster spectra, but they need a learned molecular embedding head to retrieve structures directly. Do not assume cosine between a spectral embedding and a structure fingerprint is meaningful.

### Formula must not be oracled

This is likely a hidden killer. Expanded catalogue retrieval does nothing if the true formula is excluded by precursor mass or adduct handling.

The production pipeline should:

1. Correct mode-specific precursor offset.
2. Enumerate plausible formulas and adducts.
3. Preserve the top several neutral formulas, not one.
4. Mass-index all catalogue structures using calibrated `[M+H]+`, `[M+Na]+`, `[M+NH4]+`, `[M-H]-`, `[M+Cl]-`, `[M+HCOO]-`, and other supported adducts.
5. Use isotope and fragment consistency to re-rank formulas.
6. Generate candidate structures for the union of plausible formulas.

Use a stagewise pool:

```text
direct library hits: mandatory
v1/FPNet candidates: retained
expanded catalogue top 100 by S19/multi-FP/mass
one-step analog top 64
cheap union and deduplication
S19 + cheap reranker to top 80
2 × Fwd384 on those 80
calibrated listwise output to Top 25
```

The first success criterion is not MRR. It is **true-candidate recall in the exact production retrieval path**:

- `Recall@25` before and after expansion;
- `Recall@100`;
- fraction lost due to formula filtering;
- fraction lost due to adduct mismatch;
- fraction present but below rank 25.

If CV-v4 shows baseline `Recall@25` is already above 95%, H1 has limited ceiling and H4 becomes the dominant lever. If it is below 90%, expanded retrieval is almost certainly where the missing Gold score resides.

Expected global effect: **+0.005–0.014**, potentially larger if the legacy catalogue omission rate is high.

---

## H4 — The right way to break the ranking cage

S21 harvested only about 1.36% of available Rank-1 changes because it was trying to avoid destroying Class 1 and bio-heavy queries. That was rational as a patch, but the system cannot remain a Rank-1 gate.

The correct design is a **soft-routed, full-list ranker**, not a hard three-way router:

```text
observable evidence
    ├── direct-library confidence
    ├── precursor/formula confidence
    ├── retrieval score and margin
    ├── S19-H1P score
    ├── 2 × Fwd score
    ├── DreaMS/FLARE/ICE/GL features
    ├── candidate source and natural-product prior
    ├── evidence of analog support
    └── query polarity, CE, MW, peak quality
             ↓
calibrated candidate scores
             ↓
complete Top-25 permutation
```

Do not hard-route on a predicted Class-1/2/3 label. The true class is unknown at inference, and misrouting a Class-1 query into the open ranker is exactly the failure mode that motivated the current cage.

Use a mixture of experts instead:

- A high-confidence spectral-library component gets a large calibrated boost.
- Known-structure candidates and analog candidates compete in one ranking model.
- Class probabilities enter as features.
- Class-1 locking is a separately calibrated emergency gate, not the overall router.

Train the ranker on **realistic OOF candidate sets**, including:

- all candidates returned by the full retrieval path;
- hard negatives with the same formula;
- hard negatives with similar fingerprints;
- negatives from neighboring natural-product families;
- positives without being artificially inserted into the slate;
- query splitting by molecule, scaffold, instrument, and family.

Use a listwise loss rather than binary classification. LambdaRank/NDCG is better than a top-1 classifier, but MRR itself is most compatible with a reciprocal-rank or listwise softmax objective. Reorder the whole Top 25, not only Rank 1. A truth moved from rank 8 to rank 2 still contributes `+0.375` reciprocal-rank units without requiring a risky Rank-1 switch.

Fuse scores after per-query normalization or probability calibration. Raw weights such as `Fwd=0.35` are not portable across instruments and candidate sets.

Expected global effect after candidate expansion: **+0.008–0.020**. This is plausible only if the training candidate sets look like inference. A model trained on the old Top 25 will inherit local-to-LB divergence.

---

## H3 — Class 3: biosynthetic analog generation first, de novo second

The immediate move is to score all existing `17,805` analog candidates with:

- both S20-XPhys-Fwd384 seeds;
- S19-H1P;
- formula and mass agreement;
- transformation prior;
- parent-candidate retrieval support.

That is only about 44 candidates per query on average. Inference cost is trivial relative to the value of rescuing even one Class-3 molecule.

But do not simply unlock all analogs. Generated candidates can displace correct known candidates. Require:

- valid chemical structure and valence;
- exact formula/mass consistency after the transformation;
- plausible plant biosynthetic transformation;
- support from the parent structure retrieval;
- agreement between S19 and both Fwd models;
- calibrated analog prior.

The one-step transformations should remain chemically specific: hydroxylation, methylation, glycosylation, prenylation, acylation, sulfation, glucuronidation, and related plant transformations. Mass-only mass shifts are much weaker.

For two-step analogs, use **selective expansion**:

- only top 10–30 base structures per query;
- only reaction pairs with compatible atom bookkeeping;
- exact mass and formula filtering after each step;
- canonical deduplication;
- cap at perhaps 64–100 analog candidates per query;
- prioritized reaction chemistry rather than a Cartesian product.

Before investing days, construct a small known-pair benchmark from COCONUT/LOTUS families: remove the product, apply the same generator to the parent, and measure `Recall@25` and `Recall@100`. If one-step generation cannot recover a meaningful fraction of known biosynthetic pairs, two-step generation will mostly manufacture false candidates.

A pretrained DiffMS or MS2Mol-style generator is an optional candidate source. Training one from scratch over seven days on one RTX 4080 is not realistic for this objective. Even with a pretrained model, generated structures must be formula-constrained, deduplicated, and verified by Fwd/S19.

Expected direct effect from the existing one-step analog set plus selective two-step generation: **+0.003–0.012**. The upper end requires actual generator recall, not merely lower thresholds.

---

## H2 — Fwd384 is valuable, but not because scaling is free score

Why did Fwd384 jump over S12b on the hard/HP slices?

Because those slices contain the correct molecule in the candidate set and many errors are same-formula structural isomers. A candidate-conditioned forward fragmentation model supplies information that a generic spectrum-to-fingerprint model does not: it asks, “Does this candidate explain these particular fragments?” That is a strong isomer discriminator.

The fact that the gain drops to `+0.0058` on `tof2k` and `+0.0010` on `np1500` is the important warning. Those slices have less ranking headroom and/or different error structure. A local `+0.056` on hard does not translate to `+0.056` on the LB.

### Highest-value Fwd work

Use the existing generator as the scoring backbone, then directly optimize the quantity used for ranking.

A practical objective is:

```text
softmax over a same-formula candidate set
    on spectrum-candidate similarity

+ pairwise margin to hard same-formula negatives

+ auxiliary forward-spectrum reconstruction
```

More concretely:

- Build 32–128 candidate sets around each training spectrum.
- Include the true structure and hard negatives from the real retrieval pool.
- Score candidate spectra with an entropy-weighted cosine or learned fusion.
- Use a listwise cross-entropy or MRR-oriented pairwise objective.
- Keep a generative reconstruction loss so the physics simulator does not collapse into a generic discriminator.
- Split validation by molecule/family, not by spectrum.
- Train multi-instrument and polarity conditioning explicitly.
- Retrain on 100% data only after the OOF objective and thresholds are settled.

This is much more promising than adding random negative classification heads.

### Scaling and data

Training on the full legal `train.parquet` plus MassSpecGym, Enveda-180, and newer GNPS/MassBank/MoNA data can materially help negative mode, timsTOF, high-MW natural products, and stepped collision energies. Those are exactly the known weak buckets. But I would estimate only:

- more seeds: `+0.001–0.003`;
- 25–50% larger architecture with better conditioning: `+0.002–0.006`;
- direct listwise fine-tuning: `+0.004–0.012` globally on the relevant slices.

No amount of Fwd scaling creates a candidate that was never retrieved.

### Inverse and physics models

Use inverse models as candidate generators or additional features, not as automatic replacements:

- DiffMS/MIST/Spec2Mol-style models: one-to-many, expensive, and likely to generate plausible but structurally wrong candidates.
- CFM-ID 4 and MAGMa: fast orthogonal fragmentation evidence, useful as reranker features, but unlikely to beat a well-trained candidate-conditioned Fwd model as the primary score.
- ICEBERG/GLACIER/FLARE: useful for spectral similarity and library/analog matching; do not treat them as complete structure generators.

I would not spend one of the seven days training an inverse model from scratch before H1 and H4 have been measured.

---

## Blind spots beyond H1–H5

The most important missing diagnostics are:

1. **Formula/adduct admission failure.** Every structure ranker is irrelevant if the true formula/adduct is excluded. Measure candidate retention both with oracle formula and with the real formula predictor.
2. **Negative-mode and high-MW brittleness.** S12b is already materially weaker there. This may be a larger LB source than another seed of Fwd.
3. **Stereochemistry and tautomer ambiguity.** MS2 may not distinguish stereoisomers. Use catalogue priors and direct-library evidence where fragmentation is intrinsically underdetermined.
4. **Natural-product source priors.** PubChem popularity is not the same as Enveda plant-natural-product likelihood. COCONUT/LOTUS/NPAtlas support deserves a soft prior, not a hard filter.
5. **Multi-spectrum and cross-CE scoring.** Fwd should aggregate predictions over CE values and query spectra rather than silently compare to one reference spectrum.
6. **Salt/parent and duplicate normalization.** Na adducts, salts, tautomers, and duplicate catalogue entries can create false mass matches.
7. **Halogen/formula coverage.** Your 20-channel generator covers F, Cl, S, P, etc., but not every possible halogen. Do not let model coverage artificially remove catalogue candidates before formula scoring.
8. **Candidate-source overlap.** Record whether an improvement came from external library, expanded structure DB, analog generation, or reranking. Without this, you cannot tell what will generalize private.

---

# 3. CV-v4: the definitive realistic benchmark

The goal is not another `0.93` internal score. The goal is a baseline near `0.50–0.57` that fails for the same reasons as the LB.

Build 400 stratified queries:

| Slice | Count | Construction | Observable test |
|---|---:|---|---|
| Class 1 | 100 | Latest external spectral reference retained; query preferably from a different source, CE, or instrument | Direct spectral-library matching |
| Class 2 | 220 | Target structure remains in catalogue; all target spectra removed from the reference library | Full structure retrieval and isomer ranking |
| Class 3 | 80 | Target absent from catalogue; generated or held-out analog target | Biosynthetic candidate generation plus verification |

Oversample Class 3 for statistical resolution, then reweight the final metric to several plausible test-class mixes.

The essential rule: **the evaluator creates the query, then the production pipeline generates candidates without access to the label.** No label insertion, no golden top-25, no hidden candidate rescue.

For each slice:

### Class 1

- Reference spectrum is present in the library.
- Avoid identical-file leakage by holding out the source spectrum while retaining another reference for the same compound where possible.
- Include negative/positive mode and stepped-CE variants.
- Compute false-positive rate against decoy library entries.

### Class 2

- Target structure is present in the full catalogue.
- Remove every target spectrum from the spectral library and from any training retrieval index.
- Do not use an oracle formula. Run the real formula/adduct prediction path.
- Record whether the target survived mass/formula filtering before ranking.

### Class 3

- Target is absent from all structure libraries.
- Generate it as a one- or two-step biosynthetic product of a held-out seed.
- Remove all duplicate structures, salts, tautomers, and exact analogs from the candidate universe.
- Require the analog generator to reconstruct the target; do not insert it manually.

### Evaluation

Report:

- overall MRR;
- weighted MRR using both Public-like and Private-like class mixes;
- MRR by Class 1/2/3;
- `Recall@25`, `Recall@100`, and candidate-source recall;
- formula-retention rate;
- rank-1 accuracy and median rank;
- direct-library false-positive rate;
- analog recall;
- a Public-sized 124-query bootstrap;
- paired bootstrap deltas between arms.

Run the current S12b production pipeline first. I would require its CV-v4 score to land approximately in the LB range, roughly `0.50–0.57`. If it is `0.93`, the benchmark still has candidate-slate leakage.

The two-hour implementation can be:

1. 20 minutes: select and hash the 400 queries.
2. 30 minutes: build the three exclusion/index variants.
3. 30 minutes: run the existing retrieval/Fwd pipeline with labels hidden.
4. 20 minutes: verify formula/adduct and catalogue leakage.
5. 20 minutes: produce the dashboard and paired bootstrap.

Do not train a new model during this two-hour setup. The benchmark is the control system for every subsequent submission.

---

# 4. Exact ranked seven-day execution plan

## Milestone 1 — Today, hours 0–2: CV-v4 and leakage audit

Build the benchmark above and run S12b through it.

Gate:

- CV-v4 baseline must resemble `0.50–0.57`.
- Every candidate must be produced without the label.
- Class 2 must include real formula prediction.
- Class 3 must include absent targets.

If the benchmark cannot reproduce the LB regime, stop feature work and fix evaluation first. Otherwise every result downstream is misleading.

Deliverable: `cv_v4_dashboard` and error counts for formula loss, retrieval loss, and ranking loss.

---

## Milestone 2 — Today, hours 2–8: complete external libraries and mass calibration

Ingest and normalize all host-approved spectral libraries. Add:

- exact library matching;
- cross-source consensus;
- neutral-loss and entropy matching;
- mode-specific timsTOF mass correction;
- polarity and CE awareness;
- empirical decoy threshold.

Build `G1 = S12b/S20a + expanded direct library + calibration`.

Submit only if CV-v4 shows a genuine Class-1 improvement and there is no broad regression on Class 2.

This is the fastest possible route to a discrete LB jump and should not wait for the pending submissions.

Kill rule: if the new libraries add no plausible candidate overlap in CV-v4, stop library work after one day.

---

## Milestone 3 — December 8–9: expanded catalogue retrieval

Build the mass-indexed merged catalogue and the candidate-source B pipeline.

Required diagnostics:

```text
true candidate in formula-retained set?
true candidate in full catalogue mass window?
true candidate admitted by S19/FPNet/fusion?
true candidate in top 100?
true candidate in top 25 after Fwd?
```

Use a union of old V66AG candidates and expanded retrieval initially. Do not discard the old pool until CV-v4 proves the replacement is better.

Produce `G2 = G1 + expanded top-100 retrieval + S19 + 2×Fwd384`.

Gate:

- `Recall@25` improves by at least several percentage points, not merely `Recall@100`;
- the gain survives without oracle formula;
- Class-2 and negative-mode slices improve;
- Class-1 does not regress.

Submit one expanded-retrieval arm. Do not waste submissions on small candidate-cap variants.

---

## Milestone 4 — December 9–10: full-rank uncaging

Train the realistic full-list ranker on CV-v4 candidate sets:

- S19, S20-v2, S20-v3, Fwd margins;
- direct-library evidence;
- candidate-source membership;
- formula/mass confidence;
- DreaMS/FLARE/ICE/GL features only if they show incremental OOF value;
- analog prior;
- query polarity, CE, MW, peak quality.

Replace the Rank-1-only threshold gate with a calibrated `p(candidate is truth)` model. Reorder the entire Top 25.

Important safeguards:

- class-1 direct hits receive a prior boost;
- threshold calibration uses decoys;
- ranker is trained by scaffold/family-fold;
- score fusion is rank-normalized or probability-calibrated;
- no candidate is promoted solely because it is an analog or because it has high raw Fwd score.

Produce `G3 = G2 + full-list uncaging`.

Gate: paired CV-v4 MRR improvement of at least `+0.008`, with no Class-1 degradation. If candidate recall is already high but MRR remains low, this is the most important milestone.

---

## Milestone 5 — December 10–12: Class-3 rescue

First, score the existing `17,805` analogs. Measure:

- analog candidate recall in CV-v4;
- rank contributed by S19;
- rank contributed by each Fwd seed;
- false promotion rate;
- improvement after full-list ranking.

Then add selective two-step generation from the best retrieved parents. If a pretrained DiffMS/MS2Mol checkpoint is easy to run, treat it as an independent candidate source; do not train a new generator from scratch.

Produce `G4 = G3 + analog candidates + calibrated analog prior`.

Gate: Class-3 recall must improve enough to justify the risk to the known-structure pool. If no known-pair benchmark shows credible generator recall, stop before de novo expansion.

---

## Milestone 6 — December 12–14: final robustness and private selection

Only now consider:

- direct listwise Fwd fine-tuning;
- one larger architecture;
- extra seeds;
- final multi-expert ensemble.

Train on the local RTX 4080, export weights, and use Kaggle T4 for inference only.

Before final submission:

- run bit-exact / SHA verification;
- re-run the 7.5-hour T4 budget with all candidates;
- verify Zero-NIST provenance;
- run CV-v4 with the pessimistic Private class mix;
- select by lower confidence bound and class-balanced performance, not maximum public score.

Candidate caps for the final T4 pipeline:

```text
direct library hits: mandatory
expanded structure candidates: max 100 before cheap rerank
analog candidates: max 64
cheap fusion: reduce to max 80 for Fwd
2 × Fwd384 on those 80
final output: Top 25
```

Approximate inference budget:

| Stage | Time |
|---|---:|
| Library and formula/adduct matching | 0.5 h |
| Catalogue retrieval and fingerprint ranking | 1.0–1.5 h |
| Candidate feature construction | 0.5–1.0 h |
| 2 × Fwd on at most 80 candidates/query | 1.5–2.5 h |
| Analog generation/scoring | 0.3–0.8 h |
| Ranker and serialization | 0.3–0.5 h |
| **Total** | **4.5–6.5 h** |

Keep a full hour of safety margin beyond 6.5 hours.

---

# 5. Pivot rules when `59456704` and `59458787` arrive

Interpret public score differences cautiously: one rank-1 rescue is approximately `0.008` publicly. A `0.002–0.004` difference is not evidence.

| Pending result | Diagnosis | Action |
|---|---|---|
| `S21 ≥ 0.540` | Ranking transfer is credible | Preserve S21, expand its candidate pool to Top 100, add full-list ranker. Do not change its existing thresholds until CV-v4 audits them. |
| `0.535 ≤ S21 < 0.540` | Mild positive or favorable public sample | Continue only if CV-v4 shows a paired ranking gain. Submit one expanded-retrieval/uncage arm; do not chase threshold variants. |
| `S20a > 0.526` and `S21 > S20a` | S19 scale alignment plus Fwd fusion transfers | Make S20a the base for `G2`, then add expanded retrieval and calibrated full-list uncaging. |
| `S20a > 0.526` but `S21 ≤ S20a` | Fwd fusion is hurting inside the cage | Preserve S20a; stop expanding the current additive blend. Move Fwd behind a realistic listwise scorer or into separate experts. |
| `S21 < 0.526` | Current guarded-selection logic does not transfer | Freeze ranker changes. Go all-in on external libraries, expanded candidate admission, and analog rescue. |
| `S20a ≥ 0.535` | S19/H1P scale alignment is a major surprise | Preserve S20a as a primary branch and focus only on candidate recall plus safe Class-1 gating. |
| `S21 ≥ 0.550` | The cage is genuinely broken | Do not rebuild it. Extend the same uncaging mechanism to more candidates and focus remaining time on Class 2 coverage and Private robustness. |

I would not wait for either score before starting Milestones 1 and 2. Those are independent of the pending result.

---

# 6. Submission policy

With 14–16 submissions remaining, I would spend at most 10 before the final 24 hours and reserve at least 4.

A sensible allocation:

- 2–3: library/calibration arms;
- 2–3: expanded retrieval plus Fwd;
- 2–3: full-list uncaging;
- 2: analog/Class-3;
- 3–4: final robust selections or confirmations.

Submission gates:

- CV-v4 full-test estimate improves by at least `0.005`;
- the paired public-sized bootstrap is directionally convincing;
- Class 1 is not sacrificed;
- Class 2/3 improve under the pessimistic Private mix;
- no more than two variants of a single threshold or blend weight;
- T4 runtime remains below 6.5–7.0 hours;
- Zero-NIST provenance is documented.

Public differences below roughly `0.012` are too small to make a final architectural decision. Use them to catch catastrophes, not to select winners.

---

# What I would explicitly kill

| False promise | Why it will not move Gold enough |
|---|---|
| More V66AG knob searching | 230 submissions already demonstrated the ceiling. |
| Larger Fwd architecture first | Local hard-slice gains do not solve missing candidates. Expected global gain is small. |
| More highly correlated Fwd seeds | Two seeds already add most available averaging; expected `+0.001–0.003`. |
| From-scratch de novo SELFIES/SMILES model | Training, chemical validity, formula constraints, and verification are too many uncertain stages for seven days. |
| Global Cartesian two-step analogs | Candidate explosion and false positives will cost more than they recover. |
| Raw weighted score fusion | Scale-dependent, uncalibrated, and likely to repeat S7–S11/S16 regressions. |
| Ranker trained on the existing Top-25 slate | It learns allocation in a distribution where the hard admission problem has been erased. |
| Aggressive Class-1 lock | A false exact match destroys high-value reciprocal-rank units. |
| CFM-ID/MAGMa as the sole ranker | Useful orthogonal evidence, weak as a replacement for candidate-conditioned learning. |
| Chasing public `0.575` | A public test of 124 makes leaderboard rank extremely sensitive to a few queries; Private classification is the objective. |

The winning sequence is therefore unambiguous: **complete the legal spectral libraries, build CV-v4, expand candidate admission with calibrated mass/formula handling, uncage the full candidate list, then spend the remaining compute on biosynthetic Class-3 rescue and direct listwise Fwd training.** The model work matters only after the candidate set stops excluding the answers.