Read-only audit complete. No repository files were modified, no `kaggle` command was run, and no submission was touched. The protected manifest remains:

```text
7e2c71d1d53bd7b9ea5041d84bfd0d2b60c3b97f0ad27c26da3fddf21d08fa4a
```

[cv42_manifest.json](/root/autodl-tmp/enveda-casmi-2026/experiments/cv42_ruler/cv42_manifest.json) is unchanged.

My headline decision: **run the frozen-feature S26 screening pilot first, using multi-backbone residuals, but pin Rank 1 and frame it strictly as a signal screen.** Do not retrain a clean forward backbone before screening. Do not claim the existing panels are 100% blind, and do not submit the original S20-only design without a multi-backbone ablation.

I used the scoring discipline from `kaggle-score-climb`: one-variable paired comparisons, a predeclared MDE, scaffold bootstrap confirmation, and public-checkpoint provenance treated as unverified unless its training roster is available.

## 1. Exact S20 leakage

Both checkpoints used the same declared 268,675-molecule training pool:

- S2: step 18,000, SHA-256 `dd2c3bec...`, 20.9 min.
- S3: step 24,000, SHA-256 `406ac711...`, 27.0 min.

Neither checkpoint records its realized sampled molecule IDs or training seed. Therefore, the table below is the **exact declared training-pool overlap**, not a recoverable exact list of every molecule sampled during stochastic training.

| Panel | Truth key state: train / val / blind | Candidate structures in S20 train | Candidate rows in S20 train | Slates containing ≥1 trained candidate |
|---|---:|---:|---:|---:|
| `cb` (120) | **1** / 0 / 119 | 1,139 / 2,979 | 1,146 / 3,000 | 118 / 120 |
| `hard` (500) | **0** / 2 / 498 | 6,889 / 8,194 | 10,235 / 12,500 | **500 / 500** |
| `np1500` (1,500) | **0** / 2 / 1,498 | 13,876 / 27,624 | 15,170 / 29,735 | 1,299 / 1,500 |
| `tof2k` (2,000) | **0** / 10 / 1,990 | 32,407 / 43,669 | 35,951 / 48,289 | 1,991 / 2,000 |
| `NP250` (250) | **239** / 4 / 7 | 6,483 / 27,046 | 13,471 / 57,071 | 250 / 250 |
| `sealed20` (240 scorer keys) | no truth key available | 230 / 240 | 363 / 377 | 230 / 240 |

The data source for this audit was [molecules.parquet](/root/autodl-tmp/enveda-casmi-2026/data/s19_h1p_cache/molecules.parquet) and [index.npz](/root/autodl-tmp/enveda-casmi-2026/data/s20_xphys_cache/index.npz).

Important corrections to the Stage-1 framing:

1. **`cb` is not truth-blind for S20.** `GACDQMDRPRGCTN` is in the S20 training pool.
2. **No primary panel is candidate-blind.** Every `hard` slate contains at least one candidate structure seen by S20. The same is true for 99.6% of `tof2k` slates and 86.6% of `np1500`.
3. **`NP250` must never be called S20 blind.** 239/250 truth identities were trained on.
4. **`tof2k` is not fully clean for checkpoint selection.** Its truth IDs are training-disjoint, but `AAFIPDZKAGTPMV` is position 11 in `val_mols`, and S20 selected `best_fwd_model` using `val_mols[:256]`. One `tof2k` target therefore influenced checkpoint selection.
5. `hard` and `np1500` are the only two panels currently clean at both the truth-training and checkpoint-selection level. Their `val1000` truths occur after position 256.

`sealed20.scorer_key` is not provably the true structure key, so its overlap is an upper-bound query-key check, not a leak-free truth certificate.

S22 improves the NP250 situation by excluding all 250 `enveda-np-examples` identities, but it does **not** solve candidate-pool overlap for `hard`, `np1500`, or `tof2k`. Its overlap counts for those panels are unchanged.

### Q1 decision

Use S20 S2/S3 and V9/V10 frozen predictions as a **fast signal screen**:

- Primary: `hard` and `np1500`.
- Secondary diagnostic: `tof2k`.
- Guard only: `cb`.
- Never use `NP250` as evidence that S20 is clean.

Do not retrain first. If the architecture screen passes, train a from-scratch, six-panel-blacklisted backbone before making a final leakage-certified claim. Observed training cost makes this feasible:

- S20 24k steps: 27 minutes on RTX 4080.
- S22 28k joint steps: 52.6 minutes.
- Existing fragment caches avoid the 9.5-minute S19 cache rebuild and 92-second graph cache rebuild.

A fresh panel-blacklisted forward-only backbone should therefore be approximately **30–45 minutes**, not a multi-hour blocker.

## 2. Feasibility and predicted-tensor audit

The stronger forensic correction is this: `S20-IsoSet` does not merely compress forward intensities into a scalar. It **never receives the forward head’s predicted intensity tensor at all**.

In [s20_xphys_model.py](/root/autodl-tmp/enveda-casmi-2026/src/s20_xphys_model.py:863), the set head receives theoretical fragments and binary/continuous mass-match physics maps. Its `diff_summary` is built from `peak_phys`, not from `forward_predict(...)`. The forward and isomer heads are jointly optimized, but there is no forward-output-to-isomer-head connection.

That fully explains why better forward simulation has not automatically translated into better live isomer ranking.

The checkpoint tensors are genuinely rich:

| Model | Exposed tensor | Intensity interpretation | Parameters |
|---|---|---|---:|
| V9 | `(B,K,F,6)` `pred_sqrt` | square before physical coalescing | 11.52M |
| V10 | `(B,K,F,14)` `pred_sqrt` | square and atom-gate before coalescing | 21.30M |
| S20 | `(N,F,20)` normalized probs | already normalized over valid gated slots | 26.51M full net |
| V11 | no per-peak intensity tensor | binary mass-existence/physics cross-attention | score only |
| ICE/GL | predicted peak list `(mz,intensity)` internally | current runner discards it after entropy scoring | 15.1M GL |

V9’s output is visible at [v9_fwdfrag_kit.py](/root/autodl-tmp/enveda-casmi-2026/data/quarantine_dec7/jnliang_v9_fwdfrag/v9_fwdfrag_kit.py:744), V10’s at [v10_fwdfrag_kit.py](/root/autodl-tmp/enveda-casmi-2026/data/quarantine_dec7/jnliang_v10_fwdfrag/v10_fwdfrag_kit.py:698), and V11’s independent `(query,candidate)` scoring is confirmed at [v11_isomer_crossphys_kit.py](/root/autodl-tmp/enveda-casmi-2026/data/quarantine_dec7/jnliang_v11_isomercross/v11_isomer_crossphys_kit.py:776).

I ran a short forward-only RTX 4080 microbenchmark on four real `hard` slates, `K=25`, four spectrum conditions each:

- V9: 400 candidate-condition predictions after graph/fragment preparation in about 0.88s, output `(25,256,6)`.
- V10: the corresponding 400 predictions in about 0.18s, output `(25,256,14)`.
- Fragment enumeration for 100 unique candidates: 0.31s.

These are screening numbers, not end-to-end panel timings. Existing metadata reports V9/V10 validation evaluations at 61.7s/96.0s, S20’s projected T4 cost at 1.71–3.33 minutes per 400 molecules, and ICE/GL at 213.6s/163.7s for 434 hard molecules on this RTX 4080. Feature extraction is therefore feasible within two hours if cached; ICE+GL should remain a later branch.

### Does S20 alone reach the ceiling?

The scalar evidence is hostile:

- `F1` inside live 6P: `hard -0.00001`, `np1500 -0.00013`, `cb +0.00016`.
- S20 is not even the strongest standalone forward model on every panel: V9 reaches `hard=0.83259`, versus S20 S3 `0.83076`.
- V9/V10/S20 scalar scores are highly correlated on hard, around `0.95–0.96`, but peak ownership and phantom errors can still differ.

Conclusion:

- **S20-only has an uncertain chance of clearing `+0.005` and should be an ablation, not the primary bet.**
- The best hypothesis is a **multi-backbone observed-peak residual model**: S20 S2/S3, V9, V10, then optionally ICE/GL.
- Do not concatenate raw fragment tensors. Project every backbone onto the common observed-peak grid using adduct offsets, 3 mDa coalescing and exact peak matching. Cache common features such as `p_hat`, residual, exclusive ownership, phantom mass, and cross-CE deltas.
- V11 cannot be an intensity-residual backbone. Use its scalar score or binary peak-atom evidence as a masked prior.

### The “zero graph memorization” claim needs narrowing

The absence of raw `g_mol` is useful, but does not make graph memorization impossible. A `K×K` Morgan-Tanimoto matrix is itself a structural fingerprint and can identify candidate-set roles. The correct claim is:

> No direct raw graph embedding is fed to the ranker; graph-dependent shortcut behavior must pass explicit null and ablation tests.

A Tanimoto-only model must not recover above-random accuracy on shuffled spectra. Tanimoto should be introduced as a separately switchable ablation, not treated as automatically safe.

## 3. KEEP1 bottleneck and safe Rank-1 policy

The available tail-only headroom is real but bounded:

| Panel | Current C0 | Oracle `SF_Keep1` | Headroom | Fraction needed for `+0.005` |
|---|---:|---:|---:|---:|
| `hard` | 0.77617 | 0.81500 | 0.03883 | 12.9% |
| `np1500` | 0.87313 | 0.90011 | 0.02698 | 18.5% |
| `cb` | 0.93169 | 0.94583 | 0.01414 | 35.4% |
| `np246` | 0.42716 | 0.52995 | 0.10279 | 4.9% |
| `tof2k` S12b anchor | 0.89661 | 0.92225 | 0.02564 | 19.5% |

The `tof2k` row is measured from the S12b parent, because the exact live 6P telescoping audit was not present in the repository.

There is also a stronger existing baseline that the pilot must beat:

| Panel | Live C0 | `StrictMonoCont_PinR1` C1 | C1 minus C0 |
|---|---:|---:|---:|
| `hard` | 0.77617 | 0.78296 | **+0.00679** |
| `np1500` | 0.87313 | 0.87569 | **+0.00257** |
| `cb` | 0.93169 | 0.93048 | -0.00121 |

Therefore S26 must not be compared only with live 6P. It must demonstrate **incremental value over StrictMonoCont_PinR1**.

Unconditional Rank-1 unlock is not safe:

- `hard`: KEEP1 off gives `+0.00108`.
- `np1500`: `+0.00408`.
- `cb`: `-0.00184`, despite zero Rank-1 changes, proving that changing the tail is itself dangerous.

For the first pilot, pin Rank 1 exactly. A later separate unlock gate should use:

1. A fragile base-R1 population, restricted to `library_max < 0.85` or missing support.
2. Never unlock the high-confidence `library_max < 0.75` unanimous bucket, where observed base Rank-1 accuracy was 98.5%.
3. Challenger support from at least three scorer votes and at least two genuinely distinct backbone families; S20 S2+S3 count as one family.
4. A calibrated `P(swap improves reciprocal rank) ≥ 0.90`.
5. Swap only R1 with R2, with no cascade.
6. Require at least 20 proposed swaps on nested OOF, promotion precision ≥90%, Wilson lower bound ≥80%, and net wins/losses ≥4:1.

Top-100 → Top-25 expansion is not the solution for `hard`, `np1500`, or `tof2k`: all have Recall@25 `100%`. It can only help `cb` and NP250-style weak-recall pools. S26 must reorder existing rank 2–25 candidates to earn the primary target.

## 4. `tof2k` leakage and baseline

`tof2k` is real timsTOF data: 2,000 molecules, 48,289 candidates, mean 24.14 candidates, five folds of 400.

Baseline forward ranking:

- S12b: `0.89661`
- S20 S2: `0.89402`
- S20 S3: `0.90241`
- S20 two-seed average: `0.89970`

Leakage verdict:

- S20 truth training overlap: **0/2,000**.
- S20 `val1000` overlap: **10/2,000**.
- One of those ten is in the first-256 checkpoint-selection subset: `AAFIPDZKAGTPMV`.
- Candidate overlap: **32,407/43,669 unique structures**, **35,951/48,289 rows**, and **1,991/2,000 slates**.
- ICE/GL MassSpecGym truth overlap: **0/2,000**.
- ICE/GL MassSpecGym candidate overlap: **1,088/43,669 structures**, **1,179 rows**, affecting **790/2,000 slates**.
- Exact jnliang V9/V10 training overlap cannot be certified: their checkpoints contain config/epoch/validation metrics but no training-ID manifest. I would not label them 100% blind from the available artifacts.

So `tof2k` is **truth-blind but neither candidate-blind nor fully checkpoint-selection-blind**. It is a strong secondary panel, not the sole proof panel.

## 5. Signed-off pilot specification

I sign off on this revised Stage-2.5 pilot. I do not sign off on the original S20-only claim or the blanket “zero overlap” assumption.

### Objective

Falsify or validate whether frozen predicted-spectrum residual differentials produce **incremental Rank-2–25 MRR gain over StrictMonoCont_PinR1**, without Rank-1 movement or structural shortcuts.

### Blacklist and split

Use the exact union of candidate keys from all six panels:

- 60,878 union keys exist in the local molecular cache.
- 56,461 occur in S20’s training pool.
- Removing them leaves 212,214 eligible molecules.
- Of 24,545 original same-formula groups, **19,874 are fully clean** after removing every group containing any panel candidate.
- 1,683 clean groups have at least 16 members.

For the two-hour screen:

- Use 12,000 clean groups for training.
- Use 3,000 scaffold/identity-disjoint clean groups for development.
- Reserve the remaining 4,874 clean groups.
- Precompute one outer-fold assignment using query Murcko scaffolding and candidate identity groups. No panel-derived normalization or threshold selection is allowed.
- Never train on a slate containing any blacklisted candidate identity.

### Inputs

For each query, select at most four diverse measured spectra and at most 64 observed peaks per spectrum. Train with `K=8` initially and `K=16/25` for at least half the steps.

For each observed peak and candidate, cache:

- Per-backbone `p_hat`, observed intensity `q`, log residual, matched flag.
- Slate mean/max/z/std ownership and observed-weighted exclusive gain.
- Phantom intensity sum, max, top-three phantom masses/intensities, and slate-relative phantom excess.
- Cross-CE and polarity consistency summaries.
- Pairwise Tanimoto, paired predicted-spectrum cosine and weighted peak-win count.
- The existing 6P parent score/rank as a prior, but no raw molecular graph embedding or candidate position index.

Mandatory experimental arms:

1. S20 S2+S3 residuals only.
2. S20 S2+S3 + V9 + V10.
3. Optional ICE/GL branch, masked when uncovered.

### Architecture

Use a smaller model than the proposed ceiling:

- `d=128`, four heads, peak encoder two layers.
- Candidate differential encoder.
- Three pair-biased candidate transformer layers.
- Approximately 1.2–2.0M parameters.
- Separate linear output for the residual score `Δs_k`.
- Final treatment score: `s_k = z_6P,k + λ Δs_k`, followed by `StrictMonoCont_PinR1`.
- No absolute position embedding.
- Candidate permutation must induce an exact corresponding logit permutation.

### Loss

- Tail-only listwise CE over valid candidates after masking the pinned parent Rank-1 slot.
- Pairwise margin focused on the true candidate versus higher-ranked hard negatives.
- Weight pairwise terms by reciprocal-rank impact.
- Valid-only label smoothing.
- Backbone and spectrum dropout during training.
- Fit post-hoc temperature and `λ` only on nested development folds. Do not add an unconstrained auxiliary calibration head in the screen.

### Fast benchmark

- Primary pass/fail: exact live 6P candidate orders on `hard` and `np1500`, Rank 1 pinned.
- Secondary: `tof2k`.
- Guard: `cb`, no more than `-0.001`, zero Rank-1 movement.
- Report `MRR@25`, `R2–R10`, Recall@25, fold wins, and 10,000-resample scaffold-clustered paired bootstrap with seed `20261206`.
- Compare against both live C0 and `StrictMonoCont_PinR1` C1.

### Exact Pass/Kill

**KEEP only if all are true:**

1. `hard`: treatment − C0 ≥ `+0.0050`.
2. `np1500`: treatment − C0 ≥ `+0.0050`.
3. On both panels: treatment − C1 ≥ `+0.0020`.
4. Both improvements have a paired scaffold-bootstrap 95% lower bound above zero and at least `4/5` folds positive.
5. `tof2k`: treatment − C0 ≥ `+0.0020` and no worse than C1 by more than `0.0005`.
6. `cb`: no worse than C0 by more than `0.0010`; Zero Rank-1 flips.
7. Recall@25 never decreases.
8. On 100 shuffled-spectrum null runs, top-1 accuracy is inside the 95% binomial band around `1/K`, and MRR is statistically indistinguishable from the null ensemble.
9. Tanimoto-only candidate features do not produce more than `+0.002` MRR under shuffled spectra.
10. Candidate permutation equivariance error is below `1e-5`.
11. Gains remain directionally positive in the lowest-overlap tertile of panel slates.

**Kill immediately if:**

- The S20-only branch fails, but S20+V9+V10 also fails to add `+0.002` over C1 on both primary panels.
- Any gain disappears when Rank 1 is pinned, confirming it was only a Rank-1 effect.
- A shuffled spectrum still yields material ranking signal.
- The result exists only on development groups and not on `hard`/`np1500`.
- The least candidate-overlap stratum reverses sign.
- Cached scorer overhead exceeds 30 seconds per 400 molecules, or the full cached-feature ranker exceeds two minutes on T4.
- Two seeds disagree by more than half the claimed gain.

If only one of `hard`/`np1500` passes, the result is a **Silver continue**, not a production candidate. Do not proceed to Rank-1 unlock, Top-100 expansion, Kaggle packaging, or submission from a Silver result.

### Two-hour execution order

1. 0–20 min: materialize exact six-panel blacklist and clean-group manifest.
2. 20–60 min: cache S20/V9/V10 observed-peak residuals for screening groups and four panels.
3. 60–90 min: train S20-only and S20+V9+V10 heads, two seeds.
4. 90–110 min: run C0/C1 comparisons, permutation/shuffle controls, and scaffold bootstrap.
5. 110–120 min: record Pass, Silver, or Kill.

This is the architecture gate I would sign. The decisive experiment is not “does S26 beat 6P?” It is **“does multi-backbone predicted-spectrum differential structure add at least `+0.002` over the already-strong StrictMonoCont_PinR1 baseline, independently on hard and NP1500, while surviving spectrum and graph-shortcut nulls?”**