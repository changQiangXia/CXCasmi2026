No tools were used. This audit is based only on the supplied code and measurements.

## Bottom line

Do not ship S15 as currently designed. The direct swap is a real MRR bug, the post-S12 base gap measures the wrong quantity, duplicate-candidate handling fails silently, and the supporting evidence is too sparse to validate a global unlock policy. The current rule should be treated as a promising candidate generator, not production logic.

Wait for S12b/S13b, apply the targeted fixes, and require the corrected rule to retain its gain on the locked anchors before spending a submission.

## A. S15 rigor audit

### 1. The base-gap calculation is measuring the wrong competitor

Let the original base scores be descending:

```text
b1 >= b2 >= ... >= b10
```

If `reorder_molecule_safe_residual(..., mode="s12_s2base_flare")` truly preserves original Rank 1 and only permutes Ranks 2-10, then:

```text
p_s12[0] = original Rank 1
b_ord[1] ∈ {b2, ..., b10}
```

Consequently:

```text
post-S12 gap = b1 - b_ord[1]
             >= b1 - b2
             = original Rank-1/Rank-2 gap
```

So in that case:

- Promoting Rank 3 with a lower base score increases the gap.
- Demoting the original Rank 2 increases the gap.
- S12 cannot turn the gap negative or smaller than the true original gap.
- The bug is primarily a false-veto/false-negative bug: a genuinely fragile original Rank 1 is not unlocked because S12 put a much weaker candidate at Rank 2.

The scenario where Rank 3 has a higher base score than Rank 2 means the original `base_scores` were not in descending candidate order. In that case, indexing by `cands` order is invalid anyway.

If S12 can change Rank 1, the situation is worse. A weak candidate placed at S12 Rank 1 can produce:

```python
b_ord[0] - b_ord[1] < 0
```

Then:

```python
if base_gap > tau_m:
```

does not fire, so the function can unlock a Rank 1 that was not even the base-score maximum. That is fail-open behavior. Add an invariant check.

The correct fragility anchor is the current S12 Rank 1 compared with the strongest alternative base candidate in the top window:

```python
b_anchor = float(b_ord[0])
b_alt = float(np.max(b_ord[1:]))
raw_gap = b_anchor - b_alt
```

If `b_anchor < b_alt`, fail closed rather than treating it as fragile. If KEEP1 is guaranteed and the base ordering is valid, this equals the original Rank-1/Rank-2 gap. If KEEP1 is not guaranteed, it prevents a non-maximal S12 Rank 1 from being unlocked.

Using `b_ord[0] - b_ord[1]` directly is therefore unsafe. Using the original Rank-1/Rank-2 gap is safer for the intended KEEP1 baseline, but the strongest-alternative formulation is more defensive.

### 2. The swap violates the apparent movement policy and can cost up to 0.30 MRR

`best_pos` ranges over indices 1-4, corresponding to original Ranks 2-5. The current code:

```python
out[best_pos] = out[0]
out[0] = challenger
```

moves the old Rank 1 to Rank `best_pos + 1`, up to Rank 5.

If the unlock is wrong and the old Rank 1 is the correct answer:

| `best_pos` | Old Rank 1 new rank | Swap RR | Insert RR |
|---:|---:|---:|---:|
| 1 | 2 | 0.50 | 0.50 |
| 2 | 3 | 0.333 | 0.50 |
| 3 | 4 | 0.25 | 0.50 |
| 4 | 5 | 0.20 | 0.50 |

Thus the current Rank-5 case loses up to 0.30 RR relative to a move-to-front insertion.

The intended operation should be:

```python
out = [out[best_pos]] + out[:best_pos] + out[best_pos + 1:]
```

This preserves the relative order of the displaced prefix and leaves the old Rank 1 at Rank 2. It gives the same result as the swap when unlocking Rank 2.

If `max_disp=2` is intended as a global candidate-displacement constraint, also restrict challengers to original Ranks 2-3:

```python
for pos in range(1, min(3, top_n)):
```

A Rank-3 challenger moves upward by two positions; Rank 4 or 5 would violate a strict global `max_disp=2`.

Insertion is not universally superior if ground truth was originally Rank 2-4, because it shifts those candidates down. The 11-flip result must therefore be recomputed after changing movement semantics. The supplied numbers do not establish whether the gains survive the corrected ranking operation.

### 3. `dv4` normalization cannot be certified from the supplied code

The pasted function does not show how `apply_wave7_safe_residual` constructs or normalizes `dv4`, so correctness of `dreams_v4_cos` versus `fp` cannot be verified from this excerpt alone.

Within `_apply_fragile_r1_unlock`, the relevant quantity is a local robust z over a fixed candidate window. Any consistent positive affine transformation:

```text
dv4' = a * dv4 + b,  a > 0
```

has no effect on:

```text
z4[pos] - z4[0]
```

Therefore, if `dreams_v4_cos` and `fp` are merely two affine representations of the same candidate-aligned score, the unlock gate is normalization-invariant. Extra normalization is unnecessary.

Normalization does matter if:

- they are semantically different signals;
- the transformation is nonlinear or nonmonotonic;
- availability flags depend on raw score thresholds;
- one representation has different missing-value behavior;
- zero vectors or invalid cosine values are present.

Do not divide or rescale `dreams_v4_cos` by `fp` unless `fp` is explicitly a multiplicative normalization factor with defined units. Cosine similarity should be computed with zero-norm checks and invalid values marked unavailable. Use one canonical `dv4` everywhere and add an invariance test under positive scaling and offset.

### 4. Degenerate robust scale is mishandled

Using:

```python
b_scale = max(1.4826 * b_mad, 1.349 * b_iqr, 1e-6)
```

makes the gap unstable for tied or nearly tied scores. A floating-point difference of `1e-5` becomes a standardized gap of `10`, while a difference of `1e-8` becomes `0.01`. Identical mathematical ties can therefore fall on opposite sides of `tau_m` because of numerical noise.

Use an explicit tie tolerance based on score magnitude and fail conservatively when no meaningful scale exists:

```python
tol = 1e-9 * max(1.0, float(np.max(np.abs(b_top))))
scale_raw = max(1.4826 * b_mad, 1.349 * b_iqr)

if raw_gap < -tol:
    return p_s12, "none_anchor_not_base_max"

if abs(raw_gap) <= tol:
    base_gap = 0.0
elif scale_raw <= tol:
    base_gap = np.inf if raw_gap > 0 else -np.inf
else:
    base_gap = raw_gap / scale_raw
```

This avoids a hidden absolute `1e-6` cutoff that is dimensionally tied to the particular score scale.

Also validate that `base_scores`, `fl1`, `fl2`, and `dv4` contain finite values and have exactly one value per candidate. In particular, a `NaN` `lib_max` makes `lib_max >= 0.825` false and lets the query proceed.

### 5. Duplicate candidates break the index mapping

This is a real correctness hazard:

```python
idx_map = {s: i for i, s in enumerate(cands)}
```

If canonical SMILES repeat, the last occurrence silently wins. `ord_s12` is no longer a permutation, and the robust-z window can contain the same candidate multiple times while omitting another.

The highest-rigor fix is to use unique candidate IDs upstream. If only SMILES are available, fail closed:

```python
if len(set(cands)) != len(cands):
    return p_s12, "none_duplicate_candidate_id"

if len(p_s12) != len(cands) or set(p_s12) != set(cands):
    return p_s12, "none_invalid_permutation"
```

An occurrence-aware `deque` mapping can preserve duplicates, but it cannot resolve which identical SMILES moved when the returned list contains ambiguous strings. That should be fixed with IDs, not guessed in the unlock function.

### 6. Per-candidate DreaMS fallback changes the decision threshold

Current logic evaluates the threshold per position:

```python
if is_neg_only or not (av4[0] and av4[pos]):
    threshold = tau_z + 0.25
else:
    threshold = tau_z
```

This means one missing DreaMS value can make an otherwise rejected challenger pass through the easier two-family gate. The availability of `dv4` at one position is effectively changing the model being used.

Choose the mode at query level:

```python
use_four_model = (not is_neg_only) and bool(av4[0])

for pos in ...:
    if use_four_model and not bool(av4[pos]):
        continue
    threshold = tau_z if use_four_model else tau_z + 0.25
```

Missing DreaMS evidence for a challenger should skip that challenger, not downgrade the whole decision to the easier branch.

As written, this is a moderate but real selection bug.

### 7. `neg_only` using FLARE-v1 and FLARE-v2 is not independent corroboration

`min(d1, d2)` is more conservative than their average, but it does not create an orthogonal witness. FLARE-v1 and FLARE-v2 are related model versions and may share correlated errors. The extra `+0.25` margin is an ad hoc threshold, not calibrated evidence that the pair is as reliable as the three-family branch.

Before enabling `neg_only`, estimate:

- the correlation of `(d1, d2)` on negative/unlockable windows;
- the joint null distribution of `min(d1, d2)`;
- cross-fitted error rates by domain and ion mode.

At minimum, set the threshold to an empirical joint-null quantile instead of `tau_z + 0.25`. A covariance-adjusted combined statistic is also preferable to treating the two models as independent.

Given the extremely small event count, the safest production choice is to disable the two-family `neg_only` unlock branch until it has independent validation. If that branch produced the single DreaMS34 win, disabling it will also reveal how much of S15 is actually justified.

### 8. Statistical evidence is much weaker than “11 good, 0 bad” sounds

The denominator for false-unlock risk is approximately the number of unlock events, not N=1120 queries:

- DreaMS34: 1 event;
- FRNet: 9 events;
- Cohort B: 1 event.

“0 bad among 11 selected unlocks” still leaves a very wide uncertainty interval. A rough 95% upper bound for the false-unlock probability with zero observed failures in 11 unlock events is around 24%. The three anchors are also not independent validation domains after repeated model selection.

The result is overwhelmingly driven by FRNet: 9 of 11 events. DreaMS34 contributes one event, and Cohort B contributes one. Cohort B’s one flip cannot validate cross-domain behavior.

Also verify the meaning of the reported p-values. If `p=1.0` and `p=0.9905` are ordinary one-sided p-values for a positive improvement, their direction is wrong. If they are bootstrap probabilities that S15 exceeds S12, label them as such rather than p-values. For 9 good and 0 bad, an exact pre-specified sign test would give approximately `2^-9 = 0.00195`, but that does not account for threshold selection across the `(tau_m, tau_z)` grid.

Use leave-one-anchor-out threshold selection, paired query bootstrap intervals, exact paired sign/McNemar analysis, and inspect all 11 changed candidate sets manually. Do not select another threshold on the same three anchors.

### 9. Circuit breaker

An 8% cap is a damage limiter, not evidence of safety. It should be based on active unlock opportunities, not all queries, and should have per-domain budgets.

A reasonable production structure is:

```text
global cap = min(proposed 8% cap, risk budget / upper-bound false-unlock rate)
per-domain cap = explicit, independently monitored
```

For small active samples, do not force a minimum of two unlocks. With correlated failures, two simultaneous wrong unlocks can erase much of the observed average gain. Add sequential stopping if a false unlock appears in a new domain.

## A.3 Shipping decision

Do not ship S15 as designed.

Ship only a corrected challenger after S12b and S13b resolve, using this order:

1. Wait for S12b and S13b.
2. Recompute S15 with strongest-alternative gap, insertion movement, duplicate/permutation guards, finite checks, and query-level DreaMS mode.
3. Restrict to Ranks 2-3 if `max_disp=2` is a real constraint.
4. Disable or separately validate the `neg_only` branch.
5. Require the corrected rule to improve on the safe S12 baseline without anchoring gains on HardIso.
6. If S13b materially beats S12b, evaluate S15 on S13b; otherwise use S12b.
7. Spend only one submission on a conservative corrected version.

If S12b or S13b fails to reproduce the offline ordering, stop S15 tuning. That result is more informative than another table of unlock flips on already-selected anchors.

## B. Highest-EV plan on one RTX 4080

The existing three-family result suggests that the largest near-term lever is **genuine model/rank diversity**, not another correlated FLARE peak-length variant. The fine-tuning experiment also shows that optimizing local HardIso calibration can destroy real-domain behavior.

My priority order is:

1. Build the OOF/rank-fusion harness immediately.
2. Train one genuinely orthogonal fourth family.
3. Fit a constrained meta-reranker only after the fourth family proves incremental value.
4. Treat FLARE-v3 multi-scale as a conditional improvement, preferably continued from v2 rather than trained from scratch.

A table of the options:

| Option | Expected role | Compute on 4080 | Main risk | Priority |
|---|---|---:|---|---|
| FLARE-v3, 128/150-peak multi-scale | Improve/replace the FLARE lineage | 24-36 GPUh continued; 72h+ from scratch | High correlation and calibration shift | Conditional |
| Formula-fragmentation/substructure ranker | True fourth-family signal | 36-48 GPUh plus CPU feature generation | Implementation complexity and OOD features | Main training bet |
| Cross-fitted meta-reranker | Query-dependent rank fusion | 2-8 GPUh; CPU preparation | Leakage and overfitting small anchors | High ceiling, train late |

### Day 2-5 concrete plan

A four-day window provides approximately 96 GPU-hours. Use one serial training queue on the single 4080; CPU feature generation can overlap with GPU work.

| Wall-time budget | Work | Gate |
|---|---|---|
| 0-4h | Rebuild score matrix, reproduce S12/S13, benchmark throughput | Baseline must reproduce within 0.001 |
| 4-10h | Generate formula-fragment features and grouped OOF splits | No molecule/scaffold leakage |
| 10-52h | Train fourth family | Kill at 24h if no validation trend |
| 52-60h | Locked evaluation against safe fixed blend | Require incremental gain |
| 60-84h | FLARE-v3 adapter/multi-scale continued training if fourth passes or if budget allows | Kill on calibration or general-domain regression |
| 84-92h | Fit constrained four-family OOF meta-reranker | Nested-CV gain required |
| 92-96h | Final ensemble, inference packaging, contingency | Protect baseline |

This totals approximately 44h fourth-family training, 24h FLARE-v3 adaptation, 8h meta work, and 20h evaluation/contingency. If the fourth-family pilot projects beyond 48h, shrink it rather than consuming the entire schedule.

### Fourth-family design

Prefer an explicit formula-fragmentation/substructure ranker over another masked-peak transformer. DreaMS already occupies much of the masked-peak inductive-bias space, while FLARE occupies fingerprint/substructure prediction. A candidate-specific fragmentation model has a better chance of being orthogonal.

Recommended design:

- A small sparse peak encoder, 6-8 layers or a lightweight convolution/attention hybrid.
- Candidate molecular graph encoding with formula and bond-cleavage constraints.
- Peak-to-fragment matching that scores explained intensity, neutral losses, formula consistency, and candidate-specific fragment coverage.
- Contrastive or pairwise training against true molecules and same-formula decoys, not pointwise fingerprint prediction alone.
- Formula-balanced batches with general spectra, same-formula hard negatives, and only a minority high-Tanimoto decoys.

A masked-peak contrastive fallback is acceptable only if its residual correlation with DreaMS is demonstrably low. Otherwise it will consume 40 GPU-hours to add little ensemble information.

### FLARE-v3 design

Do not train a new foundation model from scratch in this window. Start from FLARE-v2 or freeze most of its backbone and train adapters, positional handling, and score heads for multi-scale peaks.

- Use views such as 96/128/150 peaks.
- Aggregate view scores by averaging query-normalized scores; do not take the maximum over views, which changes calibration.
- Use deterministic preprocessing at inference.
- Train one broad epoch or continued-pretraining pass, then a short hard-isomer stage.
- Keep hard examples at roughly 20-30% of the curriculum, balanced across formulas and instrument domains.
- Build hard-isomer training data from the 2.54M corpus. Never train on HardIso-timsTOF-500-v2 or Cohort B.
- Calibrate only on general held-out spectra.

If FLARE-v3 cannot improve standalone retrieval but improves a fixed ensemble by at least 0.003, retain it under a fixed small weight. If it requires broad reweighting of the ensemble and degrades Cohort B, reject it.

### Meta-reranker design

Start with a constrained rank fusion before a high-capacity model:

```text
score = sum_f w_f * robust_z_f
      + w_agreement * family_agreement
      + w_gap * base_rank1_margin
```

Fit `w_f` on grouped development folds. Then try a small pairwise/listwise model only if the fixed blend leaves measurable headroom.

Useful candidate features:

- Per-family normalized score and rank within the top 25.
- Rank-1 margin and second-best family margin.
- Pairwise family agreement and minimum/maximum family scores.
- Availability indicators.
- Candidate formula/library prior and base-rank information.
- Spectrum quality: peak count, annotated intensity coverage, precursor/adduct, ion mode.
- Query metadata only where each stratum has enough independent examples.

Use group cross-fitting by molecular scaffold/InChIKey group and instrument/domain. Split spectra by molecule, not randomly by spectrum. A 200-500-tree, shallow LambdaRank model is sufficient; larger models will overfit the current anchors.

Do not train the meta model on HardIso or Cohort B and then use the same datasets to report generalization. Those should remain audit sets. Generate a large development-query set from the clean real corpus using the same candidate-generation process and grouped same-formula decoys.

### Hard kill gates

Pre-register these before training:

1. **Reproducibility gate:** New evaluation harness must reproduce the current S12/S13 numbers within 0.001. If not, stop model work and fix the harness.

2. **Provenance gate:** Every training dataset and checkpoint must have a manifest, hash, source, and confirmed Zero-NIST provenance. Check molecule/spectrum overlap and candidate leakage before training.

3. **Fourth-family incremental gate:** Require at least `+0.003` ensemble MRR over the best fixed three-family blend on two independent domains, with a positive paired-bootstrap lower bound. Standalone strength alone is insufficient.

4. **Generalization gate:** Reject if any real-domain anchor falls by more than 0.002 MRR. A HardIso-only gain does not justify a Cohort B or general-domain regression.

5. **Leakage gate:** Reject features whose importance is dominated by domain IDs, availability flags, or benchmark-specific identifiers. Check performance after removing these features.

6. **FLARE-v3 gate:** Continue only if it beats FLARE-v2 on general development by at least 0.002 or improves the fixed ensemble by at least 0.003. Kill immediately if the hard curriculum moves Cohort B by more than 0.002 in the wrong direction.

7. **Meta-reranker gate:** Require at least `+0.003` over the best fixed blend on nested OOF evaluation, across at least two domains, with 95% bootstrap lower bound above zero. If the gain disappears after shrinking toward fixed weights, use the fixed blend.

8. **Compute gate:** At every 25-30% checkpoint, compare validation trajectory with projected remaining cost. If the model is not producing ensemble improvement by the halfway checkpoint, terminate the run and spend the remaining budget on calibration and inference instead.

The key strategy is to protect the 0.524 baseline while building one genuinely independent signal and then letting a low-capacity, cross-fitted reranker exploit it. A new correlated FLARE peak scale and an unconstrained meta-model are both more likely to move calibration in the wrong direction than to deliver the required `+0.026` public improvement.