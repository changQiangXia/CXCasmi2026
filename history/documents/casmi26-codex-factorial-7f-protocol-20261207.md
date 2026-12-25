**Verdict: HOLD the run.** The nominal `2^7` is not currently a valid common factorial across the four panels, and `F5`/`F6`/`F7` are defined at least partly in terms of each other. Run it only after the contracts below are encoded and hashed.

The managed filesystem layer failed with `bwrap: No permissions to create a new namespace`, so I could not independently read the four requested artifacts or the skill file. I therefore treat the supplied numerical report as an assertion that the script must verify, not as audited fact. Public Kaggle sources confirm the hidden test is ~400 timsTOF molecules with an undisclosed class mix and that the 250-molecule panel is training-derived and optimistic: [competition data card](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data), [natural-product panel](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-natural-product-panel-benchmark).

**Blocking protocol holes**

1. **This is not one valid `2^7` on every panel.** `F1` is not estimable on `enp231`; `F7a` is described only for the `enp231` union. Mark unavailable cells `NA`, never `0`. A nominal 128-loop that toggles `F1` on `enp231` creates duplicate cells and invalid `F1` Shapley/interactions.
2. **`F7b` is not a factor.** Membership in `pc_ik14` is a diagnostic, not a ranking intervention. Keep it outside the 128 cells. If it changes the candidate universe at inference, it becomes a separate `F8`, requiring a full `2^8`.
3. **`F5` is a compound treatment.** “OOF meta” and “KEEP1/lib_max release” are two interventions. Keep them atomic and call the estimand the `F5 policy bundle`, or split into `F5a/F5b`. Do not claim separate meta or unlock effects from one coefficient.
4. **`F7a` currently depends on `F2`.** Using `D2_top25` while `F2=0` means `F2` is not actually off. Define `N1_active = D2 if arm=D2 else DNX`; `F7` may use its candidates only when `F2=1`. In the blind arm it must use DNX, never D2.
5. **The lambda statement is arithmetically inconsistent.** `0.25+0.25+0.25+0.25=1.00`, not `3.00`. Also, multiplying every linear score by a positive constant cannot change ranks. A genuine `sum_lam=3` effect must come from changed relative weights, an unscaled prior, or a nonlinear route. Do not attribute the reported gains to raw lambda scale.
6. **Candidate normalization must be factor-invariant.** Build one fixed, truth-blind master pool per model arm before scoring. Compute all per-molecule means/MADs/percentiles on that pool for every cell. Otherwise adding candidates through `F7` changes `F1..F4` scores and silently changes the factors.
7. **Core `0.527` must remain byte-reproducible.** The all-zero cell must reconstruct the frozen `V66AG N=12 + consensus + AN2 + 6P, KEEP1=True, bz(1/r)` control exactly. Assert that before producing any ablation result.

**Pre-registered operator**

Use `x=(x1,...,x7) in {0,1}^7` and the exact official metric canonicalization:

```text
score_m(x) = 1/rank_m(x) if rank_m(x) <= 25 else 0
M_p(x)     = mean_m score_m(x)
```

Use a fixed, nonsubset-dependent mixture. A defensible supervisor default is

```text
lambda = {base:1.0, F1:0.5, F2:0.5, F3:0.5, F4:0.5}   # relative only
A_mc(x) = (1.0*b_mc + sum_j x_j*0.5*z_jmc) / 3.0
```

`b_mc` is the frozen `0.527` candidate score; `z_jmc` is the same-oriented, within-molecule robust z-score of factor `j`, clipped to `[-3,3]`. Candidate absent from a model receives `z=-3`, never `NaN`. Do not refit these weights by subset or panel. OOF may calibrate each `z_j`, but it must not learn subset-specific `F1..F4` coefficients; if learned coefficients are required, split `F5` and run `2^8`.

`F1..F7` contracts:

- `F1`: full-`timsTOF` `2xS20-XPhys-Fwd384`, with `enveda-180` weight exactly `1.0`. Assert the starved variant and `IsoSet384-NP` are absent. `enp231: NA`.
- `F2`: one binary N1 treatment. Arm A replaces `OFF` with D2; arm B replaces `OFF` with two-seed DNX. For every `F2=0` cell, both arms must be bit-identical.
- `F3`: RawPeak FLARE-v1/v2 only; no post-cache model selection.
- `F4`: Pure-MS2 `DreaMS-v3/4/5 + FRNet` only. BioPrior and T5-Analog are hard-excluded; missing ICE/GL channels remain missing.
- `F5`: fold-local calibration plus routing. Use the published identity/scaffold folds where possible ([fold artifact](https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-identity-disjoint-validation-folds/data)).
- `F6`: cross-formula eligibility. `q_m` is modal-formula vote share; `fc_m = q_m`. Permit cross-formula only when `q_m < 0.50` and neutral-mass error is `<=5 ppm`; add a fixed `0.25` standardized penalty. `F6=0` requires exact modal formula.
- `F7a`: preserve baseline slots 1–12; when enabled on a valid weak-tail molecule, fill slots 13–25 from the truth-blind active-N1/FPNet union, deduplicating by official metric identity. No rescue when `lib_max >= 0.825`. High-lib candidates are never displaced.
- `F7b`: exact InChIKey14 membership counts only. Report `uncovered`, `uncovered∩pc_ik14`, and recoverable true targets. No MRR or Shapley attribution.

`F5` routing must be a fixed table:

```text
lib_max regime          KEEP1   rank-prior beta   action
>=0.85 or MISSING        True    beta_0            protect
0.70 <= lib_max < 0.85   False   beta_0/2          calibrated release
<0.70                    False   0                 calibrated weak-tail release
```

`MISSING` is a separate stratum and locks the prior; it is never treated as zero. On `np1500`, `F5` is therefore only `meta+locked`, and `F7a` cannot use a `lib_max` rescue rule unless a pre-registered “bottom slots only” branch is explicitly enabled.

Apply `F5` before `F6` eligibility and ranking. `F6=1, F5=0` may change ranks 2–25 but cannot displace locked rank 1. When `F5=1`, high/missing rows remain formula- and KEEP1-locked; only mid/weak rows receive both releases.

**Leakage and panel matrix**

| Cell | Risk | Required guard |
|---|---|---|
| `F1/enp231` | Confirmed contamination | Force `NA`; do not estimate `F1` there |
| `F1/cb,hard,np1500` | Claimed blind | Training-manifest intersection must be zero by identity and spectrum hash |
| `F2-D2/all panels` | Model may know panel targets | Use DNX as truth arm; D2-only gains on contaminated identities cannot establish acceptance |
| `F2-DNX/all panels` | “Blind” is unproven | Require both seeds, corpus hashes, and zero identity/spectrum overlap |
| `F3/all panels` | Learned FLARE may overlap | Frozen training manifest required; otherwise mark exploratory |
| `F4/all panels` | DreaMS/FRNet and `w5_clean` overlap | Verify every submodel; `w5_clean` name is not evidence |
| `F5/enp231,np1500` | `jnliang v10_cv/v9_cv/v7cp_cv/v11_cv` may be prefit | Reject cached predictions lacking `fold_id`, training manifest, and model hash; refit inner-fold models |
| `F6/all panels` | Formula consensus may encode fitted labels | Compute `q_m` from query evidence only; mask targets during generation |
| `F7a/enp231` | FPNet/D2 union can use training identities | Truth-blind list generation; hash must not change when labels are masked |
| `F7b/all panels` | Audit can accidentally become oracle injection | Keep outside ranking; if injected, new `F8` |

Use the exact guard set `official metric identity ∪ full InChIKey ∪ InChIKey14 ∪ no-stereo canonical SMILES ∪ spectrum SHA256`. Require clean fraction `>=0.90` before calling any contaminated panel result inferential. Keep structures in the candidate pool and spectra out of the reference/model training for Class-2-style validation; separately remove structures for Class-3-style validation. Never merge those scenarios.

`np1500` has `NaN` `library_max` and `NaN` `ice/gl`: preserve missingness, no zero-fill, no mean-fill. It is a regression panel, not a basis for accepting `F5` unlock or `F7a`.

**Exact statistical gates**

Use exact Shapley over every estimable subset:

```text
phi_i^p = sum_{S subset of F\i}
          |S|!(n-|S|-1)!/n! * [M_p(S union i) - M_p(S)]

I_ij^p = 2^(-(n-2)) * sum_{S subset of F\{i,j}}
         [M_p(S+i+j)-M_p(S+i)-M_p(S+j)+M_p(S)]
```

If `F1` is unavailable on `enp231`, compute the six-factor Shapley there; never impute the seventh cell.

Use `10,000` paired molecule-level bootstrap replicates, seed `20261207`, resampling indices once and applying them to every configuration. Report percentile 95% CIs and one-sided bootstrap p-values. Apply Holm correction across main effects within each panel and separately across the 21 pairwise interactions.

Accept a factor only if all hold:

- Positive Shapley in both D2 and DNX arms, with practical effect `phi >= 0.0025`.
- Positive point estimate in at least three eligible panels; `F1` requires all three eligible panels.
- No significant negative panel and context positivity `>=0.75` across its `2^(n-1)` conditional effects.
- High-lib zero-harm: `Delta_hi >= 0`, CI lower bound `>= -0.0025`, and rank-1 losses no greater than rank-1 gains. Require `n_hi >= 20`; otherwise mark underpowered.
- Any material antagonism (`I_ij <= -0.0025`, CI upper `<0`) blocks an additive interpretation, even if the bundle remains useful.

D2/DNX gate:

- Spearman correlation of all 128 configuration scores between arms `>=0.90`.
- N1 and at least five of six common-factor effect signs agree.
- DNX union recall is within two percentage points of D2 union recall.
- D2-vs-DNX effect on the leakage-clean subset has the same sign and differs from the all-target effect by no more than `0.005`.

Otherwise, D2 is not accepted as a locally established lever; DNX becomes the go/no-go arm.

For final grafting, define `J(x)=min(Delta_cb, Delta_hard, Delta_enp_clean)`. Require `J>=0.0025`, bootstrap 2.5th percentile `>0`, top-three-seat probability `>=0.80`, and the high-lib gate. `np1500` is diagnostic only. Report `I(i,j)` for every pair even if the selected bundle passes.

**Top three hidden-test traps**

1. **`STRAT × factor` reversal and MRR curvature.** The hidden class proportions and assignments are unknown, and rank 1 is worth more than all tail gains combined. A panel-wide gain can hide a rank-1 loss in one novelty/adduct stratum. Require per-stratum CIs and no sign reversal.
2. **`score_norm` and formula-consensus leakage.** Recomputing normalization after admitting a candidate changes every factor’s score; learning consensus/thresholds after seeing panel targets manufactures optimistic rank-1 lifts. Freeze the pool first, compute transforms fold-locally, and score final SMILES with the competition canonicalizer.
3. **T4 operational cliff.** A successful offline `2^7` says nothing about a 400-molecule offline rerun with the 94.3M `pc_ik14` resource, multiple generative pathways, and no internet. Benchmark the selected bundle end-to-end on 400 molecules, memory-map large arrays, preload all artifacts, and reserve a deterministic control-submission fallback within the time budget.