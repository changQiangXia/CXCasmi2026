## Bottom line

The Item-2 arithmetic is correct, but two interpretations are too strong:

1. **`NP246` is not a leak-free jnliang panel.** The best-supported training split maps `235/246` NP246 truths to jnliang’s fit set, `7` to its blind set, and `4` to `val1000`. Therefore `KEEP1=False +0.01065` explains the mechanism, but it is not clean Item-3 evidence.
2. **The `-0.02002` candidate-release effect is not a measured live damage estimate.** It is a V66AG merge-only counterfactual. Engine 2, formula consensus, and the final 6P stage can attenuate or retain it; no exact 0.527 A/B notebook is present to establish the net result.

The strongest Gold route is **candidate recall expansion with rank-1 protection**, not further tuning of the current 25-candidate reorderer.

---

## 1. Integrity and independent verification

The certified manifest SHA-256 is exactly:

```text
7e2c71d1d53bd7b9ea5041d84bfd0d2b60c3b97f0ad27c26da3fddf21d08fa4a
```

I rehashed every path represented in [cv42_manifest.json](/root/autodl-tmp/enveda-casmi-2026/experiments/cv42_ruler/cv42_manifest.json): **67/67 script, checkpoint, import-closure, and parquet hashes match**. The certified summary/report hashes also match their manifest entries.

Current-byte integrity therefore passes. Historical “untouched” integrity cannot be proven with Git because this workspace is not a Git repository; the manifest is internally complete and consistent, but not externally signed.

I independently recomputed the telescoping identity from the [audit parquet](/root/autodl-tmp/enveda-casmi-2026/experiments/cv42_error_budget/live_0527_panels_telescoping_audit.parquet):

| Panel | Live MRR@25 | A Recall | D Cross-formula | C KEEP1 lock | E Same-formula tail | Identity residual |
|---|---:|---:|---:|---:|---:|---:|
| `cb` | `0.9316931` | `0.0083333` | `0` | `0.0458333` | `0.0141402` | `0` |
| `hard` | `0.7761728` | `0` | `0.0020000` | `0.1830000` | `0.0388272` | `0` |
| `np1500` | `0.8731254` | `0` | `0.0061978` | `0.0936944` | `0.0269823` | `0` |
| `NP246` | `0.4271550` | `0.1991870` | `0.0107046` | `0.2601626` | `0.1027908` | `0` |

The reported counts also reproduce exactly: `cb` has 11 same-formula R1 errors; `hard` 183 same plus 2 cross; `np1500` 280 same plus 16 cross; NP246 127 same plus 4 cross.

### Bugs and subtle flaws found in Item 2

- **NP246 contamination is absent from the leakage audit.** It checks only D2 overlap. The 6P operator uses jnliang, not D2. NP246 is substantially exposed to jnliang.
- **The fold-asymmetry interpretation is unsupported.** `hard fold0` has D2 train overlap `98/100`; folds 1–4 have `99–100/100`. That nearly identical exposure cannot explain the huge Pure-6P difference from `fold0 = -0.00510` to `+0.042–+0.119`. The asymmetry is real, but the claimed leakage cause is not established.
- **Section-5 `E2E=-0.02002` is not end-to-end.** It replaces only V66AG S6p5 lists and never executes Cell 44 Engine-2 RRF, vanilla formula consensus, AN2, ICE+GL, or final 6P KEEP1.
- **The CIs in Item 2 are molecule-bootstrap CIs**, not scaffold-clustered CIs. The infrastructure for clustered bootstrap exists, but these panel summaries do not use it.
- **The `20% Class-3a` E2E weighting is an assumption**, not official hidden-test composition.
- **The sealed20 cause classifier has a latent precedence bug:** `isotope_13C_1Da` is tested after `ppm <= 500`. It does not misclassify the current 22 cases, but would misclassify a 1 Da shift on a sufficiently heavy molecule.
- The `truth_in_main_any` V66AG check uses candidate keys rather than official scorer keys. It does not break current parity, but it is not an identity-safe measure for generated candidates.

None of these invalidate the telescoping math. They invalidate several causal/prospective interpretations drawn from it.

---

## 2. Leakage matrix

“Train-clean” and “selection-clean” must be separated. A model can never train on a molecule yet still select its checkpoint or hyperparameters using that molecule.

| Model/artifact | Exact-fit exposure | Selection exposure | Strict conclusion |
|---|---|---|---|
| **D2** | NP250: `0/250`; overall CV3: `cb 118/120`, `hard 496/500`, `np1500 1455/1500` | Checkpoint explicitly selected on `np-dev` and `nplib`; local `np_split.parquet` is absent, so the exact selected subset cannot be recovered | NP250 is exact-row clean, **not fully leak-free**. `cb/hard/np1500` are almost entirely seen |
| **DNX** | Training excludes all five D2 holdout domains, including NP250; validation deliberately excludes NP and Fold0-hold | Inherits the D2 backbone checkpoint-selection exposure | NP250 is exact-fit clean; inherited selection contamination remains |
| **jnliang v10/v9/v7cp/v11** | Best-supported S19 split: NP250 `239 train / 4 val / 7 blind`; NP246 `235 / 4 / 7` | `val1000` and `enp206` checkpoint selection | NP246 is **not** a clean 6P panel |
| **ICEBERG / GLACIER** | MassSpecGym-trained weights; identity overlap with cb `13/120`; hard `0/500`; np1500 `0/1500`; NP250 `236/250`; sealed20 `95/240` unique keys | No CASMI-specific split manifest | cb fold3 is identity-clean but only `n=15`; hard/np1500 are identity-disjoint; NP250/sealed20 are contaminated |
| **sealed20** | D2/DNX exact holdout by construction | jnliang split maps `231/240` unique scorer keys to `train` | Valid for D2/DNX retrieval tests, **not a clean jnliang/6P lockbox** |

### Exact `fold=0` answer

`fold=0` is **not D2-held-out**:

| Panel fold0 | D2 train overlap | jnliang split | ICE/GL MassSpecGym overlap |
|---|---:|---|---:|
| `cb` | `29/30` | `30 blind_holdout` | `5/30` |
| `hard` | `98/100` | `100 blind_holdout` | `0/100` |
| `np1500` | `292/300` | `299 blind_holdout + 1 val1000` | `0/300` |

So `hard/np1500 fold0` are fit-clean for the jnliang-only 6P operator, but not for D2. One np1500 molecule was used in jnliang `val1000` selection. No panel is simultaneously clean across D2, jnliang, and ICE/GL.

The jnliang inference is strong rather than cryptographically certified:

- The common local train split contains `242,860` molecules in formulas with at least two isomers.
- The [v11 kit documentation](/root/autodl-tmp/enveda-casmi-2026/data/quarantine_dec7/jnliang_v11_isomercross/v11_isomer_crossphys_kit.py:8) states `242,829`.
- The difference is only `31` molecules (`0.013%`), with formula counts `24,593` versus `24,525`.
- All checkpoints report `val1000` and `enp206` validation metrics.

That is a very strong provenance match, but jnliang published only weights/inference code, not a signed trainer/split manifest. The strict answer is therefore: **NP250/NP246 are not held out from jnliang; CV3 is overwhelmingly held out; exact certification remains impossible without the missing trainer manifest.**

---

## 3. Actual live-chain audit and `candidate_rel > 150`

### What the chain does

The relevant execution order is:

1. [frozen_0465_code.py:2381](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/frozen_0465_code.py:2381) promotes a PubChem leader and writes `submission.csv`.
2. [frozen_0465_code.py:2443](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/frozen_0465_code.py:2443) and Cell 44 fuse the result with Engine 2 using `1/(3+r_main) + 0.6/(3+r_engine2)`.
3. [cell36_decoded.py:735](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/jnliang_0526_deep_study/cell36/cell36_decoded.py:735) applies vanilla formula consensus with `lock_r1=False`.
4. AN2 inserts only at rank 2.
5. ICE+GL are slot-preserving within same-formula groups.
6. [cell36_decoded.py:820](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/jnliang_0526_deep_study/cell36/cell36_decoded.py:820) reranks only `smis[1:]` and then locks the surviving rank-1.

`SUPPORT_LIB_TAU` is not a mitigation here. The support rule is disabled by default (`SUPPORT_ON=False`) and is absent from the 0.527 cell-36 chain.

### Correction on the alleged unit bug

Both old and new gates use **raw FPNet score differences**:

- Old channel gate: `fz_top - best_pool_fz > 150`.
- New candidate-specific gate: `raw_fz(leader) - best_pool_fz > 150`.

The defect is not comparing S to raw FZ while using an S-scale threshold. The behavioral change is using the **post-ICE/GL selected leader’s raw FZ** instead of the channel’s best raw non-pool FZ. This distinction matters: `candidate_rel` is not a mistaken comparison to `S_TAU=6`; it is a separate raw-score gate whose semantics changed.

### Measured V66AG effect

The bug-only part of the gate has a striking class-dependent precision:

| Class | Bug-only fires | Correct rank-1 promotions | Precision |
|---|---:|---:|---:|
| Class 1 | 21 | 0 | `0%` |
| Class 2 | 25 | 0 | `0%` |
| Class 3a | 24 | 22 | `91.7%` |

Direct V66AG effects:

```text
C1: -0.04067
C2: -0.05000
C3a: +0.03825
20% weighting: -0.02002
```

That is a real merge-stage conflict, but not the scored 0.527 result.

### Does the real pipeline override it?

Not by design.

- Engine 2 can dilute a wrong PC leader when the truth is strongly supported in both main and Engine 2. The catalogue replay gives one concrete case: the only changed bug decision produced a wrong PC leader, but that candidate ended at final rank 3 while the main/engine-2 truth remained rank 1.
- Formula consensus can also move it because `lock_r1=False`.
- ICE+GL can only reorder within formula.
- Final 6P KEEP1 then freezes whatever rank 1 survives.

Thus the promotion can be mitigated, but there is no hard rollback. Any surviving wrong leader becomes sticky at the final stage.

The exact 0.527 notebook, `casmi26-lb-0-527-6-scorer-fusion-analog-n12`, is not present in the repository; only references and metadata are present. Therefore:

**Definitive answer (a):** The direct `-0.02002` is real on V66AG but cannot be called net damage in live 0.527. The current repository cannot prove whether the downstream destroys or preserves it. It is definitively **not guaranteed to be overridden**, and the support-stage rescue does not operate. A full bug-on/bug-off live A/B is required before making the change.

### Genuine no-popularity head-to-head signal

I compared `main[0]` versus `pc[0]` using only MS2-derived evidence.

| Signal | C3a-unpromoted median minus main | C1 median | C2 median | AUC, C3a vs hazards |
|---|---:|---:|---:|---:|
| v10 relative score | `0.000` | `-0.457` | `-0.581` | `0.834` |
| v9 relative score | `0.000` | `-0.488` | `-0.505` | `0.827` |
| 6P relative score | `0.000` | `-0.300` | `-0.334` | `0.820` |
| D2 | `0.000` | `-0.370` | `-0.463` | `0.714` |
| DNX | `0.000` | `-0.541` | `-0.547` | `0.761` |

There is genuine separation, but the safe operating points are poor:

- `6P(pc0-main0) > 1`: E2E `+0.00360`, but still causes 2 C1 and 1 C2 leader moves.
- Strict threshold above every C1/C2 hazard: E2E `+0.00183`, only 6 C3a fires.
- `candidate_rel>150 AND main R1 is generated`: E2E `+0.00100`, zero C1/C2 leader moves.
- `r1_is_gen AND candidate_rel>150` remains the cleanest class-3 selector, but its gain is far below Gold scale.

**Definitive answer (b):** No existing single MS2 head-to-head signal, without popularity, provides Gold-scale E2E headroom. The physical signal is real but currently yields only approximately `+0.001–+0.004` after balancing the class hazard.

---

## 4. The `1/(i+1)` wall

The mechanism is confirmed.

For a formula group containing rank 1, the base-score SD on ranks 2–25 is approximately `1.90x` larger when rank 1 is excluded. Equivalently, after z-normalization, the base-score SD on ranks 2–25 collapses to approximately `0.53` when rank 1 is included. That gives the 6P term approximately `1/(0.53) = 1.89x` its nominal influence. The “doubling” description is effectively correct.

On NP246:

- Unrestricted KEEP1=False: `0.42716 -> 0.43780`, `+0.01065`, `37W/11L`.
- Only `2` rank-1 moves occur.
- Neither move changes MRR at rank 1.
- Recomputing with the rank-1 candidate placed back at the front after the unrestricted rerank reproduces almost exactly the same gain.

So the observed gain is rank-2..25 de-walling, not rank-1 unlocking.

But NP246 is not clean for jnliang. The defensible clean result is from `hard + np1500`, where the 4P models are effectively all inside the identity-disjoint blind split:

| Clean 6P change | Group-weighted delta | Scaffold-equal delta | W/L |
|---|---:|---:|---:|
| Real upstream continuous base | `+0.00331` `[+0.00162,+0.00503]` | `+0.00230` `[+0.00065,+0.00392]` | `102W/48L` |
| Pin-rank-1 shadow de-wall | `+0.00108` `[+0.00008,+0.00204]` | `+0.00081`, CI crosses zero | `59W/30L` |
| Linear-rank base | `+0.00218` | — | `76W/34L` |
| Unanimous gated full unlock | `+0.00352` | not rank-1-safe | 19 rank-1 moves |

Fold behavior for the continuous-base change:

```text
hard:     +0.00487 +0.00232 +0.00307 +0.00495 +0.00714
np1500:   -0.00136 +0.00343 -0.00079 +0.00343 +0.00237
```

This is real but modest and heterogeneous. The clean way to exploit it is to replace the artificial reciprocal-rank base with the real upstream continuous score while pinning rank 1. Global KEEP1=False and aggressive `lam` scaling are not justified.

---

## 5. `sealed20` and retrieval ceilings

I independently re-ran the 377 sealed20 queries in FP32 on the RTX 4080. The reconstructed truth ranks matched the certified ranks exactly: `max absolute RR difference = 0`.

### Same-formula versus cross-formula errors

Of the `111` rank-2..25 errors:

- `105` are same-formula (`94.6%`)
- `6` are cross-formula (`5.4%`)

All `4` additional truths within the mass window but outside Top-25 are also same-formula. Across all `115` in-window errors, the split is therefore:

```text
109 same-formula = 94.8%
  6 cross-formula = 5.2%
```

Group-weighted loss:

```text
same-formula rank errors: 0.17719
cross-formula rank errors: 0.01268
combined rank loss:       0.18987
```

The `111` rank errors contribute `0.16640` under equal-structure weighting, or `71.3%` of the total sealed20 loss. Formula identification is not the bottleneck; selecting and reranking the correct isomer is.

### Retrieval/funnel ceiling

| Gap | Measured headroom | Realistic interpretation |
|---|---:|---|
| `±10 -> ±20 ppm` | `4/377` groups | About `+0.0106` group-weighted or `+0.0167` equal-structure if all become rank 1 |
| 13C 1 Da shifts | `5` groups, `4` unique structures | About `+0.0133` group-weighted or `+0.0167` equal-structure before reranking error |
| H2O/adduct normalization | One clear 18.0105 Da case; several other bad-adduct cases | Potentially useful, but not safely quantifiable as a clean oracle |
| NP250 `<150 Da` | `4/250` missing from PubChem | **Kill as a hidden-test route:** competition hidden mass range is `157–1159 Da` |
| NP250 PubChem ranks 26–100 | `33` truths; DNX moves `20` into Top-25 at median rank 4 | Conditional MRR ceiling approximately `+0.0279`; not directly additive to live |
| `lib_max >= 0.90` PC bypass | `4/9` Class-3a Top-25 misses | Worth testing only when main leader is generated/anomalous |
| PubChem rank 78/88 | `2` Class-3a misses outside the five-slot PC budget | Larger PC candidate budget can recover them |
| Class-3b truly absent from PubChem and pool | Unmeasured | Highest ceiling, least credible evidence; needs a new lockbox |

The `<150 Da` symptom is real on NP250 but is **not transferable to the stated hidden-test mass range**. It should not consume Item-3 time.

---

## 6. Item-3 decision table

| Rank | Direction | Realistic leak-free E2E gain | Why it can or cannot reach Gold | Validation plan | Runtime / T4 / Zero-NIST |
|---|---|---:|---|---|---|
| **1** | **Recall-first candidate expansion with protected rank 1** | Central `+0.006–0.010`; plausible `+0.012–0.015`; downside near zero if rank 1 is pinned | This is the only route with enough independent headroom: PubChem ranks 26–100, isotope/adduct-normalized windows, and class-3 retrieval. Pure reranking of the existing 25 cannot plausibly close `+0.013` | Freeze 0.527 byte parity; test four arms: Top100 tail, isotope/±20 window, generated-main high-library bypass, continuous-base de-wall. Require cb no R1 harm; hard/np1500 positive; sealed20 retrieval recovery grouped by scorer key; new identity/scaffold lockbox for gate fitting | Existing model inference only. My sealed20 full FP32 rerun took `22.6s` on RTX 4080; T4 should remain far below 8.5h. Uses train/COCONUT/PubChem and existing host-approved MassSpecGym weights; no NIST |
| **2** | **Cross-source promotion repair** | Central `+0.001–0.004`; optimistic `+0.006` | Direct V66AG shows large conflict, but downstream mitigation is unmeasured. The clean generated-main/MS2 gates produce only `+0.001–+0.004` | Full bug-on/off A/B on identical candidate lists through Cell44, formula consensus, ICE+GL, and final 6P. Require zero C1 R1 harm and positive C2/C3 balance. Verify catalogue regression where the wrong PC1 currently falls to rank 3 | Essentially free compute; high strategic value because it removes a known hazard, but not Gold-capable alone |
| **3** | **Safe 6P de-walling / continuous upstream base** | Central `+0.002–0.003`; hard-heavy panels could see `+0.005` | Strongest statistically clean behavioral effect, but the gain is too small in natural-product guard panels | Compare live reciprocal-rank base versus real upstream score on all hard/np1500 folds; pin rank 1; scaffold-clustered paired bootstrap; require no cb degradation | Free; no new model; deterministic and Zero-NIST. Excellent secondary component, weak standalone Item 3 |

### Dead ends to explicitly kill now

- Further tuning or new seeds for D2/DNX. Their clean gains are below decision grade and the D2 NP route carries selection leakage.
- Global `KEEP1=False`. It hurts cb, and its NP246 gain is contaminated.
- Famous-NP popularity, `pc_margin`, or unconditional PubChem promotion. This is the known selection bias.
- Global `candidate_rel > 150`. Its precision is `0%` on C1/C2 despite being strong on C3a.
- `<150 Da` PubChem retrieval as a hidden-test strategy; hidden molecules start at 157 Da.
- More aggressive `lam` scaling alone. It usually produces less than `+0.002`.
- Further ICE/GL fine-tuning or new external spectral libraries, especially anything with uncertain NIST lineage.
- Re-ranking the existing Top-25 harder. The sealed20 loss is already dominated by same-formula ordering and Top-25 membership; most remaining truth is outside or poorly retrieved.
- The public `analog-n12` delta. It is approximately `+0.001`, its exact source notebook is not present, and it does not address the required `+0.013`.
- NP246 as an unqualified 6P lockbox.
- Treating the `-0.02002` V66AG counterfactual as an achieved live gain without a downstream A/B.

## Recommended first track

Start **Track 1: Recall-first candidate expansion with rank-1 protection**.

Do not begin with another reranker or another 0.527 post-processing sweep. The highest-probability path to `>=0.540` is to expand the candidate set using public, Zero-NIST-safe structures and then let the already-strong formula/ranker stack choose among a richer union. Keep the incumbent rank 1 unless two independent non-popularity signals agree. Use the continuous upstream base as the only secondary ranking change, because it survives scaffold clustering.

A realistic sequencing is:

1. Reproduce 0.527 byte-for-byte.
2. Test bug-off as a separate control, not as the main track.
3. Add Top100 and isotope/window rescue.
4. Add generated-main-gated high-library membership.
5. Verify on CV4.2 and the identity-clustered panels.
6. Add continuous-base de-walling only after candidate expansion is stable.
7. Keep the best 0.527 submission as the fallback until a leak-free arm clears `+0.005`; only promote it to the final submission after the T4 replay.

No repository file, submission, or Kaggle state was modified during this audit.