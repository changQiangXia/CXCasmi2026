The local container could not run `bwrap`, so I could not re-execute your artifacts. The following distinguishes measured evidence from inference and gives the exact tests that would change the decision.

## 1. Audit of the NP250 Result

### Verdict

The dual-FIORA signal is credible enough to pursue. The claimed deployable gain is not yet established.

Evidence in favor:

- The June interaction is not a single-model artifact: `0.15 Frozen-OS + 0.20 timsTOF` beats each FIORA alone by roughly `+0.033 MRR25`.
- The `+10/-1` R@25 rescue pattern has exact McNemar two-sided `p=0.0117` before accounting for weight selection.
- Improvement survives across positive-only, negative-only, and dual-polarity subsets.
- The fixed PubChem universe has no popularity prior, so the result is not merely the `+0.15 × pop` shortcut.

The important unresolved risks are:

| Risk | Assessment | Kill test |
|---|---|---|
| Weights selected on the same 219 queries | Real optimism risk | Scaffold-grouped nested CV |
| Common natural-product benchmark | Likely optimistic domain | Low-popularity analogue benchmark |
| Truth absent for 13/219 | Fine for whole-denominator MRR, but no rescue possible | Report whole and conditional metrics |
| `z` normalized inside Top-100 | May not transfer to Top-25 or 5,200-parent normalization | Preserve parent-universe moments |
| Exact-molecule non-overlap only | Insufficient against scaffold/analogue leakage | Official-key plus scaffold overlap audit |
| Unsupported-adduct rows | Model score missing, not zero evidence | Route as missing, stratify whole denominator |
| FLARE on top of dual-FIORA | Already measured harmful: `0.4423 → 0.4372` | Do not use FLARE as a hard-PubChem score |

High truth popularity does not invalidate the fixed-universe comparison by itself: no popularity feature was used. It does make the benchmark chemically easier and better represented by FIORA training analogues. The 99.7th-percentile popularity says these are unusually well-studied natural products, not representative hidden Class-2/3 molecules.

`z_arr` normalization is a more serious trap than it first appears. A FIORA score standardized over 100 hard PubChem candidates is not interchangeable with one standardized over the full 5,200-candidate parent universe. Candidate-set enrichment changes the mean, variance, and resulting weight calibration. Recompute the deployment transform with the same normalization surface used by `V66AG`.

Also rerank by the official metric key. Canonicalize each candidate with the pinned RDKit, reduce to the tautomer-canonical InChIKey14, and collapse duplicates by taking the maximum score per key. Raw PubChem-row rank is not the metric rank.

### Falsifiable NP250 acceptance test

Use five molecular-scaffold folds, not random molecule folds:

1. Fit the two FIORA weights on four folds using a predeclared coarse grid.
2. Score the untouched fold with those exact weights.
3. Repeat, preserving the whole denominator.
4. Bootstrap molecules or whole scaffold clusters 10,000 times.
5. Separately test the 30 truths at raw FPNet rank `26–100`.

Proposed acceptance bar:

- Held-out mean MRR25 gain `≥ +0.015`.
- Paired 95% CI lower bound `> 0`.
- Positive gain in at least `4/5` scaffold folds.
- Pop-zero stress gain `≥ +0.008`.
- Tail rescue produces at least `8` net truth@25 promotions out of those 30 candidates.
- No polarity, adduct, or formula-ambiguity subgroup loses more than `0.005`.
- Full-universe FIORA normalization retains at least half the Top-100 gain.

If the gain disappears after full-universe normalization, it is not deployable in the current `probe_one` pathway.

### Why FLARE can have truth `z=+0.91` yet rank 1 exactly zero times

That is not a mathematical contradiction. It means the truth is usually above the candidate mean but is almost never above the maximum of 100 hard decoys. The quantity that matters is:

```text
margin = z_FLARE(truth) - max(z_FLARE(nonmatching decoys))
```

A positive truth mean with a systematically negative maximum margin is exactly what hard-isomer collapse looks like.

My ordering of explanations:

1. Hard positional isomers, tautomers, and synthetic analogues, especially the Top-25 fraction with Tanimoto `>0.7`.
2. Candidate representation mismatch between PubChem SMILES and the structures seen in FLARE training.
3. Spectrum aggregation mismatch: `enp`, source ID, CE merged spectra, or missing CE handling.
4. An actual score-path bug.

The `0/10` on `w5_IN_TRAIN` is suspicious, but being in-training does not guarantee rank 1 against deliberately hard candidates.

### Fastest decisive diagnostic

Run one matched `2×2` replay on the 10 `w5_IN_TRAIN` molecules, using the same candidate identities in all four panels:

| Panel | Spectrum representation | Candidate representation |
|---|---|---|
| A | Original training spectrum | Original training candidate rows |
| B | Original training spectrum | PubChem SMILES re-encoding |
| C | NP250 spectrum/CE merge | Original training candidate rows |
| D | NP250 spectrum/CE merge | PubChem SMILES re-encoding |

For every panel, output:

- Raw candidate score vectors.
- Official tautomer-canonical InChIKey14 rank.
- Truth-minus-best-decoy margin.
- Best-decoy Tanimoto and formula.
- Truth and winner SMILES before/after normalization.

Interpretation:

- A ranks truth first, B does not: candidate-key/representation mismatch.
- A and B work, C/D fail: spectrum, CE, `source_id`, or aggregation mismatch.
- A already fails with a negative margin: FLARE scoring behavior/model, not just the NP250 harness.
- All panels fail while winners have Tanimoto `>0.8` and margin `<0.1`: genuine hard-isomer collapse.

This is much more informative than another aggregate benchmark. Ten molecules are not enough for a final generalization claim, but they are enough to isolate the mechanism.

## 2. Highest-EV `S16` Design

### Option comparison

| Option | What it fixes | Regression risk | Verdict |
|---|---|---:|---|
| (i) Post-`V66AG` `e004` outsider rescue | Extra candidates already available | Medium, because post-merge reordering bypasses calibrated list logic | Fallback only |
| (ii) Pre-merge `sc_top25 ∪ raw_fz_top75` dual-FIORA | Candidate recall and PubChem tail | Medium | Highest ceiling |
| (iii) Top-25 dual-FIORA plus negative-mode specialist | Rank quality, especially where ICE/GL are blind | Low | Best first deployment |
| (ii) + (iii) | Coverage plus ranking | Medium, but separable | Highest risk-adjusted combination |
| Add FLARE-v2 to hard-PubChem dual score | No proven benefit | Measured local loss | Do not do |

Option (i) is weaker than it appears because `e004_candidate_inputs.json` may already contain many of the raw ranks `26–100`. Its true incremental coverage needs to be computed as:

```text
unique e004 candidates outside old top25
∩ candidates with raw FPNet rank 26–100
∩ FIORA-supported-adduct candidates
```

If that intersection is small, post-level rescue has little headroom.

### Recommended rollout

**`S16a`, safe Top-25 upgrade**

Start from the exact scored `S15c` output. Add only:

- Dual-FIORA scores for the existing Top-25 candidate list.
- For `ionization_mode == negative`, neutralize the demonstrably blind `ICE+GL` contribution.
- Keep FPNet as the anchor.
- Use FIORA only where its adduct is supported; do not fabricate zero scores elsewhere.
- Watch its marginal gain relative to `Y2 R1 Gate`, not standalone FIORA MRR.

This changes ranking but not candidate coverage, making it the cleanest one-variable test for the remaining pre-midnight slot.

**`S16b`, pre-merge tail surgery**

After `S16a` validates:

1. Build `U = top25 by old sc ∪ top75 by raw FPNet fz`.
2. Deduplicate `U` and every other source by the official metric key.
3. Preserve FPNet/FIORA normalization from the full parent universe.
4. Compute `D = 0.15 z(Frozen-OS,stepped) + 0.20 z(timsTOF,stepped)`.
5. Apply this before `V66AG` performs its `out[:25]` truncation.
6. Retain all original `e004` source candidates.
7. For a candidate entering only from raw ranks `26–100`, require evidence from both FIORA models and exact precursor/formula consistency. Start conservatively by challenging positions `10–25`, leaving positions `1–9` untouched.
8. Fill the final 25 by calibrated score/fusion, not by concatenating two rank lists.

Do not preserve `FLARE-v2` as part of `D`. It may remain in the broader `S2` fusion if it already helps there, but the NP250 evidence rejects adding it to the hard-PubChem FIORA score.

**`S16c`, outsider backfill**

Only after `S16b` scores well:

- Add post-merge `e004` outsiders that are absent from both old `p['pc']` and `U`.
- Require the outsider to score highly under both FIORA models.
- Insert at tail/mid positions first.
- Measure net truth@25 gains and rank demotions separately.

### Exact local validation

Evaluate `S15`, `S16a`, and `S16b` on identical candidate lists and denominators:

- `NP250` normal.
- `NP250/lib`, `nospec`, and `dbdrop`.
- `pop=0` in two forms:
  - Truth popularity zero while decoy popularity remains. This is the adversarial low-pop test.
  - All popularity zero. This checks pool mechanics without the prior.
- `P_CB` and `P_HARD`.
- Strata: positive/negative/dual mode, supported/unsupported adduct, truth raw rank `≤25` versus `26–100`, formula-unique versus formula-ambiguous.

Use paired, scaffold-grouped bootstrap. Do not select a rescue threshold on exactly the same queries used to report significance.

Suggested gates:

| Gate | `S16a` Top-25 | `S16b` tail surgery |
|---|---:|---:|
| NP250 whole denominator | `ΔMRR25 ≥ +0.010` | `ΔMRR25 ≥ +0.015` |
| Paired 95% CI | lower bound `>0` | lower bound `> +0.005` |
| Scaffold folds | positive in `≥4/5` | positive in `≥4/5` |
| `pop=0` stress | `Δ ≥ +0.006` | `Δ ≥ +0.010` |
| Truth@25 | no coverage change | `176 → ≥184` |
| Tail rescue | rank improvement only | at least `8` net promotions |
| `P_CB/P_HARD` | no loss larger than `0.003` | no loss larger than `0.005` |
| Negative mode | must not regress | must not regress |

If `S16a` fails its gold-scale local gate, do not spend the last pre-midnight submission on it. If `S16a` passes and `S16b` has not been tested, submit `S16a` only.

## 3. GPU Jobs and the Leaderboard Gap

### The gap is probably not a missing FIORA weight

The official data defines three hidden novelty classes: public-library compounds, structures with no public spectra but present in PubChem/COCONUT, and genuinely novel structures absent from PubChem ([official dataset description](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)).

Every Top-100 PubChem/FIORA improvement is exactly zero for Class 3 by construction. If your generator/S2 path does not already propose candidates for those molecules, no amount of reranking can recover them.

For a Class-3 share `f3`, the possible score contribution is:

```text
f3 = 0.10: mean reciprocal rank 0.49 contributes +0.049
f3 = 0.20: mean reciprocal rank 0.245 contributes +0.049
```

Thus the entire `0.526 → 0.575` gap can plausibly be Class-3 candidate generation. The `0.021` Gold gap could be only about `0.105` mean reciprocal rank on a 20% Class-3 stratum, or `0.21` on a 10% stratum.

The `#1–#10` cluster is also evaluated on only about 31% of the test set, so exact ranks contain material public-sample noise ([leaderboard description](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard)). Do not optimize the last few leaderboard decimal places without corresponding paired local evidence.

### Job ranking over the remaining eight days

1. **Class-3/Class-2 candidate generation and coverage.** Highest ceiling because it attacks the only error mode no PubChem ranker can solve.
2. **G1 clean FIORA audit, then one validated clean-seed model.** Mandatory provenance check and a stable marginal ensemble member.
3. **Adduct-aware FIORA/formula-conditioned retrieval.** Valuable if the fraction of molecules with only nonstandard adducts is meaningful. The 25% spectrum share alone is not enough; molecule-level impact may be much smaller.
4. **Full-data FIORA for final deployment, after clean-seed validation.** More training data is likely useful, but a full-data checkpoint has no honest OOF score and can be highly correlated with existing FIORA members.
5. **Selective external-library/cross-adduct retrieval.** Only add high-yield sources; generic database expansion historically adds decoys as fast as answers.
6. **G2 hard-PubChem FLARE fine-tune.** Worth doing only after the `2×2` diagnostic proves the score path is clean. Validate on an untouched hard-isomer set, not NP250.
7. **Another generic MIST/MassFormer/DreaMS ranking head.** Usually redundant without a distinct candidate-generation mechanism; poor eight-day risk/reward.

For the next 3–4 hours:

1. Run the `--exclude-fold0-decoys` audit first. If the current timsTOF result depends on decoy leakage, stop the entire deployment plan.
2. If clean, train `seed=1337` on the clean split and evaluate its marginal gain inside `FPNet + Dual-FIORA`, not standalone MRR.
3. Only then launch full-data training.
4. Skip `seed=2026` unless seed 1337 shows nontrivial residual diversity. Same-data seeds are often correlated above `0.98` and provide little ensemble gain.
5. Swap the second seed for an adduct-aware run only if the molecule-level unsupported-adduct analysis shows real exposure.

The decisive near-term experiment remains `S16a`, followed by controlled raw-tail rescue. FIORA can plausibly move you from `0.526` toward Gold, but its local `+0.033` must not be treated as an expected leaderboard jump. The larger, brutal conclusion is that a candidate-only pipeline has a structural score ceiling, and the top cluster likely found a way around it.