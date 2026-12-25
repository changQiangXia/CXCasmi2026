My short answer: the next gains should come from fixing the confidence gate and adding a conservative fallback submission—not from inventing another chemistry scorer. With a strong `0.532` control and only 3 untouched submissions, false top-1 swaps are much more expensive than missed borderline swaps.

## Silent defects worth checking first

These are separate from `argmax(:nb)`.

1. **`nanargmax` can still crash or reward missing coverage.**

   In L3A/L2/L3B, `_srnp.nanargmax(b_fwd)` and `_srnp.nanargmax(b_xat)` are called without first checking that any finite score exists. An all-NaN vector raises `ValueError` and could terminate the live scoring run.

   More subtly, `nanmean` averages over each candidate’s available blocks. A candidate missing an unfavorable model can therefore receive a higher composite score. `margs >= 2` does not fix this because it also permits different candidates to be evaluated on different two-block supports.

   Fix the consensus layer by requiring a common support—preferably all primary blocks finite for both incumbent and challenger. If you want to tolerate one missing block, impute it to the worst finite score in that block for the query and use the same support for every candidate. Missing evidence should never improve a score.

2. **`ik14` is not a safe output-identity key.**

   The first 14 InChIKey characters exclude stereochemistry and isotope information, and standard InChI also normalizes some protonation/tautomer distinctions. Distinct submitted molecules can therefore share `ik14`.

   In `pure_r1_only`, deduplicating an authored Base-25 list by `ik14` can delete a valid stereoisomer or tautomer, shrink the list, and cause tail filler to enter. That changes the output beyond the intended top-1 swap.

   Use the exact submission molecule ID as the deduplication key. If representations of the same candidate must be merged for scoring, keep separate layers:

   - ranking identity: canonical isomeric structure plus ion/adduct when relevant;
   - output identity: exact `molecule_id`.

   Audit how often a selected challenger shares `ik14` but not exact identity with an incumbent. If it happens on live queries, this is a higher priority than any new model.

3. **The weighted mixtures are not actually “all five paradigms.”**

   `b_ig`, `b_jn4`, and to some extent `b_fwd` and `b_bi` combine raw scores before voting. Unless `_sr_blk_from_dicts` already calibrates every input to a common probability/log-odds scale, weights such as `0.7`, `0.35`, and `0.20` have no stable meaning. One high-scale model can satisfy a mixture gate while another opposes the swap.

   That matters most for L3B, which is meant to be the strict high-confidence override.

   Preserve each model’s individual score. Require agreement in rank or sign across the members, or standardize each model over the same candidate support before combining. “At least K of N favor the challenger and no more than M strongly oppose it” is more faithful to an all-model gate than a raw weighted sum.

4. **The lanes apply inconsistent safety evidence.**

   L3A is the largest top-1 jump available and does not consult ICEBERG/GLACIER at all. Correct precursor mass cannot by itself rescue a candidate that strongly contradicts the fragment evidence; wrong adduct or formula hypotheses can create precisely that failure.

   Also, `neg_acid_ok` protects R1 swaps but not `MASS-TOP8`. If the acid-count invariant is credible, it should be applied consistently to every place that can promote the candidate. If it is not credible, it should not veto a large subset of R1 swaps.

   Finally, a non-finite `lm` currently falls through `if lm < SR_R1_TAU_LIB` and can enter L3B, the lane intended for high-library-match queries. Missing `lm` should route to the unchanged control result.

5. **Calibration is an offset model, while mass error may depend on m/z and adduct.**

   A polarity-specific median offset removes a constant bias but not an m/z-dependent calibration slope. It also mixes adducts and charge states. This is not automatically wrong—the robust median may be preferable to a noisy affine fit—but it should be treated as a model to validate, not an invariant.

   Require calibration anchors to be corroborated by at least two model families, not just `lm >= 0.85`. Fit any slope with strong shrinkage toward zero and retain it only when it improves residuals over held-out anchors and across m/z. The default should remain the current offset.

## Ranked ideas I would actually test tonight

### 1. Coverage-aware, noncompensatory consensus

This is the strongest immediate change. It attacks both crash risk and false-positive swaps without proposing any new candidate or fitting a new threshold.

Retain the existing score and margin thresholds, but apply them to individually calibrated models with identical support. Use a minimum-agreement rule such as:

- both forward models favor the challenger;
- S56 favors it;
- bi-encoder and adapter evidence do not strongly oppose it;
- each ICEBERG/GLACIER component is finite and no component has a large negative margin;
- every constituent of `jn4` is finite, with a fixed majority required.

Run this as a strict safety variant first. If it produces too few swaps, relaxing to a majority is still preferable to arbitrary weighted compensation. Do not tune the majority count on the 288 timsTOF residuals.

### 2. A top-1-preserving fallback submission: bounded promotion to Rank 2

This is genuinely different from the killed novel-to-Rank-2 insertion because it concerns Base-25 candidates and uses existing evidence.

For borderline evidence where the current policy would either make an unsafe Rank-1 jump or do nothing:

- keep the original top-1 untouched;
- swap the challenger with Rank 2, or move it into Ranks 2–3 with a bounded displacement.

If Rank 1 is correct, MRR remains exactly `1.0`. If Rank 1 is wrong and the challenger is correct, Rank 2 earns `0.5` instead of a much lower rank. The risk is confined to cases where Rank 1 is already wrong and another candidate in the affected tail is correct.

A simple swap with Rank 2 is safer than moving a Rank-12 candidate to Rank 2, because it does not shift Ranks 3–11 downward. This deserves one untouched submission slot as a diversity hedge. Do not replace high-confidence top-1 swaps with it; use it only for evidence below the existing full-swap threshold.

### 3. Robust m/z-aware mass calibration with shrinkage

This is the most promising independent physical improvement.

Using corroborated high-confidence incumbents as anchors, fit:

`ppm_error ≈ polarity_offset + polarity_slope × precursor_mz`

with a robust regression and shrink the slope toward zero. Add an adduct term only if every stratum has sufficient support. Keep a linear model unless a quadratic term is clearly stable under leave-one-query-group-out validation.

Accept it only if:

- the slope has the same direction in both halves/polarities;
- removing influential anchors does not flip it;
- it improves absolute residuals for untouched anchors;
- the queried calibration point remains inside the anchors’ m/z range.

Use the resulting calibrated center for `MASS-TOP8` and L3A. If not, retain the current polarity offset. This uses no labels and is falsifiable entirely from the test queries.

### 4. Give each model query-local scale before voting

Raw margins have different meanings on an easy query, where one candidate is isolated, and a flat query, where the top five scores are nearly equal. Current hard thresholds therefore confound absolute evidence with query difficulty.

For each model, use the same finite Base-25 support to compute a robust spread—`MAD`, interquartile spread, or rank differences—and evaluate the challenger margin relative to that spread. Use this only for agreement/veto decisions; retain the original absolute-margin gates as an additional requirement.

This is not the killed coarse `-log1p(rank)` reranking. It does not sum ranks or move candidates by rank alone. It asks whether a model’s stated preference is exceptional for that query. If the transform does not preserve model ordering and simply rescales margins, its behavior should be easy to audit.

### 5. Independent peak-level safety veto using already-frozen evidence

Use the existing Engine-1/library evidence as a veto, not a new scoring model.

Before permitting a large jump, verify that the challenger does not have substantially worse:

- number and intensity mass of matched peaks;
- precursor-consistent matched peaks;
- matched-peak mass residual;
- library coverage after removing one dominant peak.

The goal is not to select candidates; it is to prevent a smooth neural score from overriding a candidate with clearly better direct spectral support. Require large, one-sided degradation before vetoing so this does not become another tuned threshold. If the frozen evidence only contains a composite cosine score, skip this—reconstructing peak matching from multiple sources would take too long and introduce new failure modes.

### 6. Aggregate multiple spectra only when they share a true query identity

Check whether `test.parquet` contains more than one spectrum for the same unknown `molecule_id` under the same adduct/polarity. If so, aggregate evidence across those scans before ranking. That is a legitimate identification problem and can substantially reduce noise.

If the mapping is one unknown molecule to one spectrum, close the idea. Do not construct a test-time similarity graph across unrelated queries late tonight. Exact candidate propagation through near-duplicate spectra is seductive, but false edges between isomers can produce highly confident errors, and the number of truly resolvable cases is probably small.

## What I would leave alone

- **Per-candidate score normalization across the test set:** possible hubness correction, but prevalence and model familiarity are confounded. Only worth a quick diagnostic if common candidates have large support; not worth a night submission.
- **New exact-fragment/formula scorers:** chemically attractive, but composition enumeration, adduct handling, and tolerance calibration cannot be validated robustly in 60 minutes.
- **More seeds, more ensembles, or another embedding split:** the existing evidence already shows tiny ensemble changes destroying calibrated margins.
- **Candidate universe expansion:** only the clean universe-alignment fix should be trusted now.
- **Any rule discovered by optimizing the 288 timsTOF residuals:** use those residuals to audit precommitted rules and count signed events, not to select coefficients or cutoffs.

## Practical stop rule

Use `CLEAN_F0` as three checks, not an optimization set:

1. Exact parity audit: all differences from `0.532` must correspond to intended candidate insertions and explicit swap/promotion events.
2. Signed timsTOF audit: report how many swaps are added, removed, and flipped, plus how dependent each is on one model or exceptional missingness.
3. Leave-one-family-out audit: any proposed rescue that disappears when one family is removed is not an all-paradigm rescue.

If the implementation is done before 22:45, reserve one untouched submission for the strict coverage/noncompensatory variant and one for the top-1-preserving Rank-2 hedge. Keep the third pending the actual scores and any catastrophic parity discrepancy. After roughly 00:30, change only outright correctness bugs and commit reproducibility—no more feature work.