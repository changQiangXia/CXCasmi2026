The short diagnosis: **the gap is mostly candidate coverage plus selective Rank-1 correction, not a monolithic model-quality gap.** The official metric is MRR@25 after tautomer canonicalization and comparison of InChIKey14, so stereochemistry and tautomers are irrelevant to matching. The hidden set contains ~400 molecules, 1–16 spectra per molecule, and 10 adducts ([official metric and data description](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview)).

## 1. Where the gap actually comes from

With 125 public molecules:

- One missing candidate moved to Rank 1: `+1/125 = +0.008`.
- One Rank-2 candidate moved to Rank 1: `+0.5/125 = +0.004`.
- The current mid-group average reciprocal rank is about `0.086/0.21 = 0.410`, or average rank ~2.44. An average mid-group success is therefore worth about `0.0047`.

Consequently:

- `0.526 -> 0.547` is about 4.5 average mid-group corrections, or 2.6 missing-to-Rank-1 successes.
- `0.526 -> 0.575` is about 10.4 mid-group corrections, or 6.1 missing-to-Rank-1 successes.
- `0.547 -> 0.575` is only about 7 Rank-2-to-Rank-1 successes on public.

**A difference of one or two favorable molecules can create a large apparent leaderboard gap.** Treat public deltas below roughly `0.008–0.016` as weak evidence, not proof.

My central decomposition of the total `+0.049` is:

| Component | To 0.547 | 0.547 to 0.575 | Mechanism |
|---|---:|---:|---|
| Candidate recall, multi-spectrum union, top-100 rescoring | +0.008 | +0.010 | Recover truths outside the original top 25 or present for only one acquisition |
| Same-formula isomer Rank-1 separation | +0.009 | +0.008 | Correct candidates already present but ranked 2–25 |
| Rank calibration, mode/source/class gating | +0.003 | +0.005 | Negative-mode specialists, source-neutral priors, cross-spectrum evidence |
| FIORA and other simulator adaptation | +0.001 | +0.004 | FIORA-timsTOF, negative specialist, possibly DreaMS retrieval |
| Novel/analog/de-novo candidates | +0.000 | +0.001–0.002 | Exact class-3 recovery; low precision |
| **Total** | **+0.021** | **+0.028** | These are estimates, not independent additive gains |

The evidence is internally consistent:

- 98% of in-pool ranking errors are same-formula constitutional isomers.
- The 21% mid-group contributes 0.086 of a possible 0.210, leaving `+0.124` MRR. That entire number is an oracle upper bound requiring perfect ordering.
- An independent leak-free hold-out report found 98 of 109 wrong molecules were absent from every candidate list, not merely misranked ([report](https://nihalsulaiman.com/blog/leak-free-validation-casmi/)). That is a different pipeline, but it should force a recall audit on yours.

### (a) Why `disp<=2 / KEEP1 / TailLock 11–25` stalls

Those are hard decision rules, not calibrated correctness models.

- `disp<=2` identifies agreement, not truth.
- `KEEP1` protects against expensive false demotions, but also preserves low-confidence wrong Rank-1 candidates.
- `TailLock 11–25` prevents tail promotions precisely where a correct promotion would be worth `+0.007–0.008` on public.
- Unlocking tails globally caused S7/S8/S10 to lose `-0.04` because false promotions contaminated high-confidence Rank-1 cases.

The safe replacement is a **selective expected-MRR challenger**:

1. Keep the S12b ordering as the base score.
2. Train a cross-fitted residual reranker using base rank as a margin feature.
3. Permit at most one Rank-1 challenger per molecule.
4. Require low base Rank-1 confidence, high formula-aware challenger evidence, and agreement between FIORA and at least one independent expert.
5. Select the operating threshold only on molecule-grouped out-of-fold predictions.

Do not replace the gate globally. Add a challenger path and retain `KEEP1` for high-confidence cases. A same-formula listwise or pairwise ranker trained on hard negatives is materially better than asking the existing score difference whether displacement is at most two positions.

### (b) Candidate retrieval is probably the largest ceiling increase

Yes, high-score teams are likely doing a broader multi-stage candidate search than “whatever V66AG ranked first, truncated to 25.”

The specific opportunity is larger than ordinary top-100 expansion because:

- Each molecule has 1–16 spectra.
- The same truth may be recalled by one spectrum and missed by another.
- There are 10 adducts, so neutral-mass conversion and electron/adduct corrections matter.
- Different candidates may survive for positive and negative spectra.

The correct object is a **molecule-level candidate union**, not a per-spectrum top-25 list:

1. Generate candidates from each spectrum and adduct interpretation.
2. Apply mode-aware neutral-mass correction and formula inference.
3. Union across all spectra and candidate generators.
4. Retain roughly top 100–200 per molecule.
5. Rank-normalize the expert scores.
6. Use a formula-aware neural reranker to produce the final 25.

This union must happen **before Wave-8 truncation**. If the upstream ranker has already discarded ranks 26–100, later neural models cannot recover them.

Candidate source should be used to generate candidates, but not as a learned popularity feature. The independent report’s massive leaky-validation failure also argues for molecule-, scaffold-, source-, and tautomer-disjoint validation.

### (c) Fine-tuning ICEBERG/GLACIER is lower value than the FIORA path

The FIORA-timsTOF result is genuinely promising, but it is not yet a submission-level gain. Epoch 2 improved a held-out hard-ranking metric, not the complete candidate pipeline.

Priorities:

- **FIORA multi-CE and negative specialist:** high value. FIORA has negative coverage and already shows large hard-set gains.
- **ICEBERG/GLACIER timsTOF fine-tuning:** medium-to-low value. They are 100% blind in negative mode, positive-mode errors may overlap heavily with FIORA/FLARE, and full training consumes scarce time.
- **DreaMS:** potentially more valuable as a frozen spectrum encoder for candidate retrieval than as another fine-tuned forward simulator.
- **Spec2Mol:** useful as a candidate generator, provided FIORA scores and formula/substructure filters validate its output.

The test is not whether another simulator improves its own MRR. The test is whether the final per-molecule MRR improves after rank normalization. Compute expert error correlation first. If FIORA and ICEBERG/GLACIER rank the same molecules correctly, adding their votes merely compounds correlated errors.

Before trusting the FIORA gain, verify that fold 1 is separated by molecule/InChIKey14 and near-duplicate spectral cluster, not merely by spectrum row. A source-external or molecule-clustered hold-out is mandatory.

### (d) Pure de novo is a trap as a primary ranker

Open de-novo models can contribute, but ranking their output above database and analog candidates is high variance in seven days.

The defensible use is:

- Retrieval plus one-step analog expansion.
- Formula and fragment consistency filtering.
- FIORA scoring.
- Reserve ranks 21–25 for novel generated candidates after the high-confidence database list.

That placement means a generated candidate can help a molecule with no database hit without displacing the top database candidates. As a standalone architecture, expect `+0.001–0.004`; a `+0.015` de-novo gain would require several exact novel InChIKey14 hits and is not a robust plan.

## 2. Top five gold bets by risk-adjusted value

| Priority | Bet | Mechanism | Expected incremental LB | Falsification test | Kill condition |
|---|---|---|---:|---|---|
| 1 | **Multi-spectrum top-100 union -> formula-aware top-25 reranker** | Union across spectra, adducts and sources; extract features from FIORA/FLARE/DreaMS and fragment evidence; train on same-formula hard negatives; rerank before Wave-8 truncation | +0.010–0.020, 3–4 days | Recall@100 minus Recall@25 improves by at least 5 percentage points; reranker gains +0.004 molecule-grouped OOF MRR | Recall gain under 3 points; formula-heavy errors worsen; top-25 loses a candidate that was present; source-specific gain only |
| 2 | **Cross-fitted rank matching and expected-MRR challenger** | Per-query rank normalization; base-margin residual model; separate calibrators by mode, formula cardinality and weak/nonweak; at most one Rank-1 replacement | +0.005–0.012, 1–2 days | Paired molecule bootstrap shows positive delta in at least two strata; challenger precision at least ~0.45–0.50 | Gain exists only on public-like data; threshold unstable across folds; source membership drives the result |
| 3 | **FIORA-timsTOF 20/40/60 superposition plus negative specialist** | Choose checkpoint on downstream MRR; calibrate each CE; use FIORA+FLARE for negative mode; exclude ICEBERG/GLACIER there | +0.003–0.008, 0.5–1.5 days | Gains survive rank normalization and occur in untouched mode/source strata | P_HARD improves but downstream MRR does not; negative stratum does not improve; entropy makes FIORA dominate fusion |
| 4 | **Source-neutral PubChem challenger with Y2 2x2 gate test** | Promote PubChem candidate only when base Rank-1 is low-confidence and FIORA/FLARE agree; remove source/popularity features from correctness model; test source gate off/on × Y2 off/on | +0.003–0.009, 1–2 days | Source-feature ablation leaves gain intact; NP250/private-proxy wins without `lib`/`nospec` damage | Gains disappear when source features are removed; Y2 gate blocks most promotions; any material public-library harm |
| 5 | **DreaMS/analog retrieval plus reserved de-novo tail slots** | Frozen embedding nearest-neighbor and one-step analog candidates; formula filter; FIORA rerank; place at ranks 21–25 | +0.002–0.006, 3–4 days | Recovers novel truths absent from current top 100; at least 3–5 disjoint molecules per 300-row hold-out | No new InChIKey14 hits; generated candidates displace top-20 database candidates; tail damage exceeds tail gain |

Strictly by short-term gain per day, bets 2 and 3 can pay back first. Bet 1 is still priority one because it raises the ceiling needed for a robust `0.555+`.

ICEBERG/GLACIER full fine-tuning is effectively bet 6: plausible `+0.001–0.004`, positive-mode only, and dependent on low error correlation with FIORA and FLARE.

## 3. Remaining blind spots

| Blind spot | Failure mechanism | Required check |
|---|---|---|
| **Per-spectrum rather than per-molecule union** | Truth appears in one spectrum but is eliminated by another spectrum’s top-25 list | Union candidates across all spectra before truncation; aggregate candidate-level evidence |
| **Leaky fold-1 evaluation** | Same molecule, tautomer or near-duplicate spectrum appears in training; apparent FIORA gain reverses on test | Split by InChIKey14, tautomer key and spectral cluster; add source-external hold-out |
| **Raw score fusion** | FIORA entropy, FLARE scores and other simulators occupy incompatible scales; one expert dominates | Rank normalize per query; fit cross-fitted calibration; use a meta-ranker on ranks and margins |
| **Correlated simulator count as independent votes** | FIORA, ICEBERG and GLACIER repeat the same errors and become overconfident | Measure pairwise correctness correlation and oracle-union headroom before blending |
| **Source/popularity leakage** | Ranker learns the Enveda/public-library prior, which reverses between visible and hidden populations | Source-blind scoring; source ablation; stratified validation |
| **PubChem promotion versus Y2 gate order** | Promotion before Y2 gets vetoed; promotion after Y2 bypasses safety; both can double-count evidence | Explicit 2x2 factorial test; one final arbitration model rather than stacked `if` rules |
| **Hard `weak` boundary at 0.825** | The `+0.003` is less than one Rank-2-to-Rank-1 event on public and may be threshold noise | Sweep the threshold; replace with smooth calibrated probability; require two folds |
| **Negative-mode dilution** | ICEBERG/GLACIER vote with no negative evidence and pull FIORA/FLARE candidates down | Negative-specific expert set; never include blind positive-only models in negative fusion |
| **Tautomer and stereoisomer handling** | Internal tautomer variants may be useful for simulation, but duplicate output keys waste slots; summing variants inflates some candidates | Keep tautomers internally; collapse final candidates by standardized InChIKey14; aggregate with max/noisy-OR rather than naïve counts |
| **Mass/adduct offset** | Positive-mode +0.49 mDa and adduct-specific electron corrections can exclude the true graph under tight fragment matching | Learn residual calibration by mode, adduct and fragment; do not apply one global shift |
| **FIORA metric transfer** | P_HARD improves while final MRR stalls because the true candidate is absent or fusion changes the top ranks | Gate every simulator on final candidate-list MRR, not its internal metric |
| **Public LB overfit** | A 0.004 delta is one Rank-2 correction; several apparently different submissions are statistically indistinguishable | At most two public probes per major decision; choose final model using molecule-grouped hold-out |

The tautomer issue is more important than it appears: the official comparator canonicalizes tautomers and ignores stereochemistry. Use one internal representation for simulation if useful, but **one and only one final slot per InChIKey14**.

## 4. Next-24-hour priority queue

1. **0–60 minutes: close the FIORA gate**

   Evaluate epochs 2–5 and `prob_avg(20,40,60)` on the complete downstream ranking task. Require:

   - molecule-grouped fold validity;
   - positive and negative strata both measured;
   - final MRR improvement of at least `+0.003`;
   - no important stratum below `-0.005`;
   - no reliance on a single checkpoint or seed.

   Keep S12b frozen. A higher P_HARD number without downstream MRR is not enough.

2. **1–3 hours: candidate-survival and multi-spectrum audit**

   Build the molecule-level candidate union across every spectrum and source. Measure Recall@25/50/100/200 overall and by:

   - mode;
   - formula cardinality;
   - class proxy;
   - library-hit versus database-hit versus novel;
   - current rank bin 1, 2–10, 11–25, 26–100, absent.

   If Recall@100 exceeds Recall@25 by less than 3 points, bet 1 is not supported. If it exceeds it by more than about 8 points, top-100 rescoring is the main project.

3. **3–6 hours: cross-fitted challenger model on the existing pool**

   Use S12b as a base margin. Train rank-normalized, source-blind residual models by mode and formula cardinality. Permit only one Rank-1 challenger. Gate on:

   - promotion precision of roughly 0.45–0.50;
   - positive paired-bootstrap delta;
   - improvement in at least two independent strata.

   This is the fastest route to a safe `0.004–0.010` gain.

4. **6–12 hours: formula-aware top-100 reranker**

   Use same-formula constitutional isomers as hard negatives. Add FIORA’s three CE views, FLARE ranks, explained fragment intensity, neutral-loss consistency and calibrated mass residual. Keep source flags out of the scoring model.

   Reject if the gain comes only from one public-like subset or if candidates recovered from ranks 26–100 do not survive into the final top 25.

5. **8–14 hours: negative specialist and source/Y2 factorial**

   This can run alongside the reranker once the split is fixed. Build FIORA+FLARE negative-mode ranking, explicitly excluding ICEBERG/GLACIER. Run the PubChem promotion and Y2 gate as a 2x2 experiment rather than stacking both rules.

6. **12–20 hours: one-change public probes**

   Submit in this order:

   - S15c if it passed its gate;
   - the same winner plus FIORA three-pass only;
   - the calibrated challenger only if a molecule-grouped hold-out is clearly positive.

   Do not submit a bundle of candidate expansion, source promotion, FIORA changes and new gating in one step. Keep S12b as the fallback and preserve the S14c zero-bio hedge for the private class-3 shift.

7. **20–24 hours: launch the slow candidate channel without promoting it**

   Start DreaMS/analog retrieval and one-step generated candidates in the background. Keep them outside the top 20 until they demonstrate novel-molecule recovery on the leak-free hold-out. Reserve ranks 21–25 only after the database and analog channels are ranked.

The safe path to `0.545–0.555` is therefore: **molecule-level candidate union -> rank-normalized, source-blind stack -> one calibrated Rank-1 challenger -> negative/mode specialization -> preserved zero-bio hedge.** The unsafe path is another global tail unlock, unrestricted PubChem promotion, or a pure de-novo ranker.