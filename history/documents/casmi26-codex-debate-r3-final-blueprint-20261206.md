# Final Locked Consensus: Waves 11–13

Status at **2026-12-06 09:00 UTC**:

- RTX 4080 verified: **32,760 MiB total / 32,229 MiB free**.
- Read-only Kaggle check: `S16a = 0.510`; `S16b` and `S16c2` remain **PENDING**; `S12b = 0.526` remains the scored anchor.
- The S17-v10 deployment smoke remains **RUNNING**; its v5 receipt is **not yet independently verified**.
- Live gold boundary snapshot: ten teams at **0.549–0.575**, fifteenth at **0.543**. Use **0.543–0.550** as the moving gold line.
- No repository files were edited, created, or deleted. No Kaggle push or scoring submission was made.

The blueprint below is locked. **Execution remains gated on the clean S17-v5 receipt and explicit user approval before every scoring submission.**

---

## 1. Wave 11: H1-MultiFP and the second upstream bet

### Locked primary architecture

H1-MultiFP is the primary bet. The existing [Scorer](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/long/inference.py) recomputes candidate fingerprints through `features.structure(s, cfg["fp_bits"])`, so changing the fingerprint bundle and model dimensions requires no Outer Cell 10 interface rewrite. Do not reuse the current Long checkpoint; retrain with the 4,263-bit vocabulary.

| Item | Locked value |
|---|---|
| Spectrum input | Up to **96 peaks**; `[mz/1000, sqrt(intensity), log intensity, precursor-minus-mz/1000]` |
| Spectrum encoder | Width **256**, **4 Transformer layers**, **8 heads**, FFN width 1,024, Pre-LN |
| Metadata | Precursor, mean CE, CE-known flag, polarity; adduct embedding size **30** |
| Embedding | **256** |
| Molecule tower | `4263 → 512 → 256`, GELU, dropout 0.1 |
| Multi-FP | **Binary, exactly 4,263 bits** |
| Fingerprint composition | Morgan radius 2: **2,048**; Morgan radius 3: **1,024**; RDKit Path: **1,024**; MACCS: **167** |
| Auxiliary head | `256 → 4263`; per-bit clipped positive weights |
| Loss | Hard-negative listwise CE + `0.5 × BCE` |
| Temperature | **0.07** |
| FP score weight | **2.0** |
| Batch size | **256 molecules on 16-bit mixed precision / 32 GB 4080** |
| Hard negatives | **32 per query** |
| Negative pool | **256**, same-formula candidates first, then nearest mass; deduplicate by metric IK14 |
| Optimizer | AdamW, peak LR **2.5e-4**, weight decay **0.01**, gradient clip 1.0 |
| Schedule | **80 epochs × 1,000 steps = 80,000 steps**, 4,000-step warmup, cosine decay to `2e-5` |
| Early stopping | Patience **5**, minimum validation improvement **0.003** |
| Data sampling | `N_source^0.5` weighting; all polarities represented; one random spectrum per molecule per step |
| Seeds | One seed first: **42**. No second seed unless downstream gates pass |
| Refit | Refit only after all gates, for the selected best-epoch count on allowed training identities |

**Fingerprint ruling:** binary Multi-FP wins. Count or log-count fingerprints require a different normalization and turn the auxiliary head into a count regression problem. They do not preserve the existing cosine/BCE contract tightly enough for the final week.

Use canonicalized, stereo-removed structures before generating all fingerprints. The exact scoring form remains:

```text
score_i = cosine(spectrum_embedding, molecule_embedding_i) / 0.07
        + 2.0 * dot(multifp_i, predicted_fp_bits) / 4263
```

### Locked canonical adduct table

Use `OTHER=0` and canonical IDs `1..29`. This exact vocabulary covers **2,538,643 / 2,539,608 = 99.9620%** of train spectra and **1,213 / 1,213 = 100%** of visible-test spectra.

| ID | Canonical | Train rows | ID | Canonical | Train rows |
|---:|---|---:|---:|---|---:|
| 1 | `[M+H]+` | 1,324,585 | 16 | `[2M+Na-2H]-` | 1,431 |
| 2 | `[M-H]-` | 465,688 | 17 | `[2M+CH2O2-H]-` | 665 |
| 3 | `[2M+Na]+` | 190,033 | 18 | `[M-H2O]+` | 624 |
| 4 | `[M+Na]+` | 178,092 | 19 | `[M-CH3]-` | 619 |
| 5 | `[2M+H]+` | 92,041 | 20 | `[M-2H]-` | 454 |
| 6 | `[M+CH2O2-H]-` | 83,188 | 21 | `[M]-` | 446 |
| 7 | `[2M-H]-` | 56,172 | 22 | `[2M+NH4]+` | 378 |
| 8 | `[M+NH4]+` | 53,452 | 23 | `[M-H2O-H]-` | 285 |
| 9 | `[M+Cl]-` | 27,511 | 24 | `[M-H5O3]+` | 230 |
| 10 | `[M-H2O+H]+` | 21,682 | 25 | `[2M+C2H4O2-H]-` | 187 |
| 11 | `[M+K]+` | 18,955 | 26 | `[M+C2H4N]+` | 158 |
| 12 | `[M]+` | 8,818 | 27 | `[M+3H]3+` | 138 |
| 13 | `[M+C2H4O2-H]-` | 7,436 | 28 | `[M+2Na-H]+` | 110 |
| 14 | `[M-2H2O+H]+` | 3,439 | 29 | `[2M+K]+` | 109 |
| 15 | `[M+2H]2+` | 1,717 | **0** | **`OTHER`** | **965** |

Mandatory aliases:

```text
[M+FA-H]-       -> ID 6  [M+CH2O2-H]-
[M+H-H2O]+      -> ID 10 [M-H2O+H]+
[2M+FA-H]-      -> ID 17 [2M+CH2O2-H]-
[M+AcOH-H]-     -> ID 13 [M+C2H4O2-H]-
```

Apply this mapping in **both `prepare.py` and inference**, before the adduct embedding. The previous 469,608-row zero-map is closed.

### Zero-leakage validation protocol

1. Train the holdout model on structure folds **1–3**, excluding every Val1000, Fold0, NP250, VT0, hard-panel, and S2-v3 OOF identity by metric IK14.
2. Select the checkpoint on fold **4**, again with all final-gate identities excluded. Never select an epoch using Val1000 or LB.
3. Report `best_validation_model.pt` before any refit on:
   - **Val1000_SameFormula:** 933 molecules.
   - **Val1000 \ Fold0:** 733 molecules.
   - **Fold0_hold = Val1000 ∩ Fold0:** 200 molecules.
   - **NP250:** all 250 identities.
4. Replay the production path by evaluating the **current `0.65 × long + 0.35 × v80`** and the H1 replacement on identical spectra and candidate lists. Reproduce the logic behind the [Val1000 report](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/spec_long_v80_v1_val1000_report.json).
5. Run Outer Cell 10 end to end so both `neural_candidate_features.parquet` and `outsider_neural_features.parquet` are regenerated. Assert identical candidate membership, nonzero H1 application count, valid hashes, and no fallback.
6. Only then refit on allowed fold 1–4 identities. Never evaluate the refit checkpoint on Val1000, Fold0, NP250, or any reserved OOF identity.

### Locked Outer Cell 10 fusion

First integration:

```text
z_neural = 0.50*z(long) + 0.30*z(H1_MultiFP) + 0.20*z(v80)
```

After H1b passes:

```text
z_neural = 0.40*z(long) + 0.25*z(H1_MultiFP)
         + 0.20*z(H1_DreaMS_MultiFP) + 0.15*z(v80)
```

Each arm is z-normalized **within the same molecule and candidate order** before blending. Candidate sets remain frozen. No VT change is authorized.

### Go / kill gates

| Gate | GO | Immediate KILL |
|---|---|---|
| H1 standalone MRR@25 | `>= 0.805` on 933 same-formula queries | `< 0.780` |
| H1 versus Long | median within-query Spearman `rho <= 0.92` | `rho > 0.94` |
| Outer Cell 10 MRR | `>= 0.82525`, at least **+0.004** over `0.82125`; paired bootstrap lower bound > 0 | delta `< +0.002` |
| Fold0_hold | delta `>= +0.003` over current blend | any point regression below `-0.003` |
| NP250 end-to-end | delta `>= 0`, no classified Rank-1 harm | Rank-1 harm `> 0.005` |
| T4 overhead | added H1 inference `<= 20s` | runtime or fallback breach |
| No-op parity | zero H1 weight produces parent SHA-256 | any byte difference |

Between the GO and KILL thresholds is **DEFER**, with no scoring submission.

### Wave 11b ruling: train H1-DreaMS-MultiFP

Train **one** DreaMS-2048d + Multi-FP adapter model. Do not train another H1 seed or a 2D-GINE clone.

| Component | Locked value |
|---|---|
| Spectrum backbone | Frozen DreamsFP-D2 2048-d embeddings |
| Spectra per molecule | Up to 16 |
| Spectrum adapter | `2048+34 → 768`; 2 residual blocks; 2-layer, 8-head cross-spectrum attention; mean-plus-attention pooling |
| Molecular tower | `4263 → 768`; 3 residual MLP blocks; projection to 512 |
| Loss | InfoNCE at `0.07` + `0.5 × Multi-FP BCE` + `0.25 × soft-Tanimoto` |
| Training | Seed 4242; batch 512; 30 epochs × 500 steps; LR `2e-4`; weight decay `0.02`; 1,500-step warmup; cosine decay; BF16 |
| Negative pool | 512; 32 hard negatives |
| Deployment | Outer Cell 10 fourth arm and a gated PubChem Top-100 feature via S2-v3 |

Why: a second seed mostly reduces variance, while a GINE duplicates molecular structure already captured by Multi-FP. The DreaMS adapter creates the only credible **spectrum-backbone** orthogonality that can improve both Outer Cell 10 and PubChem Top-100.

H1b is killed unless all hold:

- Standalone Val1000 MRR `>= 0.785`.
- `rho(H1b,H1) <= 0.88` and `rho(H1b,long) <= 0.88`.
- Incremental Outer Cell 10 delta `>= +0.002`.
- Positive PubChem Top-100 delta of at least `+0.002` across `TruthPop0` and `RealPop`.
- No Rank-1 harm above `0.005`; T4 overhead `<= 20s`.

Failure kills the branch permanently. Do not repair it with a second seed.

---

## 2. Wave 12: S2-v3, H4s, FCLC, and Socket 1

Wave 12 does not begin unless Wave 11 clears its Outer Cell 10 gate.

### Locked OOF cohort

Build one cohort **D** of exactly **2,400 unique molecules**:

- **500** from `P_HARD`.
- **900** from `NP1500`.
- **1,000** from `P_2K`.
- Deduplicate by official metric IK14 and connected Murcko scaffold.
- If deduplication lowers the count, deterministically backfill from remaining `P_2K`, then `NP1500`, by fixed seeded hash.
- Exclude every Val1000, Fold0, NP250, VT0, and final-gate identity.
- Exclude all D identities from H1-MultiFP, H1-DreaMS-MultiFP, and all new adapters.
- Assign deterministic, stratified 5-fold groups so neither metric identity nor scaffold crosses folds.
- External confirmation panels: **NP250**, **P_HARD**, **VT0_fair350**, and **Cohort-B**, never used for fitting.

### Locked feature list

All features are candidate-aligned by metric IK14 and standardized only within each molecule, using training-fold statistics:

- **Query/rank:** inverse rank, rank buckets `{1,2–5,6–25}`, signed/absolute ppm, formula match, formula-group size, spectra count, adduct count, positive/negative coverage, CE count, `library_max`.
- **Long:** z-score, cosine, FP score, gap to query leader, residual versus v80.
- **H1-MultiFP:** z-score, cosine, FP score, leader gap, residual versus Long.
- **H1-DreaMS-MultiFP:** z-score, cosine, FP score, leader gap, residual versus H1/Long.
- **D2/DreamsNX:** D2 z/cos/FP, DNX-v1 z, DNX-v2 z, availability masks.
- **ICE+GL:** ICE, GL, minimum, mean, ICE/GL gap to the incumbent leader, availability masks.
- **FLARE:** FLARE-v1 z, FLARE-v2 z, consensus, leader gap, validity.
- **Physics:** FR score, fragment share at one/two cuts, top-10 explained share, mass prior, adduct-derived mass error.
- **Cross-channel:** neural consensus, simulator consensus, neural–simulator disagreement, missing-feature count.

Strictly excluded: source/library IDs, molecule IDs, raw SMILES/InChIKey, popularity, citations, documents, LOTUS flags, dataset provenance, and any NIST-derived signal. Popularity may be evaluated only as a separate labelled arm; it cannot rescue a failed source-blind primary.

### Locked S2-v3 model

- Fixed Top-100 candidate universe from S17; candidate membership never uses truth.
- LightGBM LambdaRank: 600 trees, LR `0.025`, 15 leaves, minimum 80 rows per leaf, feature fraction `0.75`, bagging fraction `0.85`, L2 `2.0`.
- Relevance labels: truth at rank 1 = 3, ranks 2–5 = 2, ranks 6–25 = 1, otherwise 0.
- Low-capacity conditional logit: L2 `C=0.25`, completely query-relative.
- Locked OOF score: `0.70*z(LambdaRank) + 0.30*z(conditional logit)`.
- All scalers, calibrators, and blend constants are fit inside the four training folds and applied to the untouched outer fold.
- S2-v3 GO requires pooled `delta MRR >= +0.003`, positive in 4/5 folds, at least two predeclared panels, and Rank-1 harm `<= 0.005`. Otherwise Wave 12 stops.

### H4s conditional Expected-RR gate

For a challenger `c` at frozen rank `r ∈ [2,10]` and incumbent leader at rank 1:

```text
Delta E[RR@25] = (1 - 1/r) * (p_c - p_1)
```

Using cross-fitted conditional-logit probabilities, promote at most one challenger per molecule only when `Delta E[RR@25] > 0.004`. Keep ranks 11–25 locked and preserve the candidate multiset exactly.

The complete Wave-12 bundle must satisfy all:

- Pooled OOF `delta MRR@25 >= +0.004`.
- Paired molecule bootstrap 95% lower bound **> 0**.
- Positive delta in **>= 4/5 folds**.
- Positive delta on **>= 2 panels**, including NP250 or P_HARD.
- Rank-1 harm `<= 0.005` on each confirmation panel.
- Promotion precision `>= 0.55`.
- Calibration slope in `[0.7,1.3]`; no claim without calibration.
- BH-FDR `q <= 0.05` across at most 12 predeclared H4s variants.
- Zero candidate insertion, zero rank 11–25 movement, zero source-ID dependence.

Failure of any gate permanently kills H4s for this competition.

### One fixed FCLC replay

Use the exact public FCLC mechanism from the [captured notebook](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_kernels/casmi26-skip-weak-sims-guard-the-leader/casmi26-skip-weak-sims-guard-the-leader.ipynb):

```text
FCLC_LIB_MAX       = 0.75
FCLC_MAX_RANK      = 3
FCLC_MIN_GAP       = 0.04
FCLC_MIN_REL_GAP   = 0.15
```

Run it once on existing S17 ICE/GL scores. It may only move a fully scored, duplicate-free, same-formula candidate from rank 2–3 to rank 1 when ICEBERG and GLACIER select the same candidate; both absolute and relative margins pass; and Engine 1 ranked that candidate first for at least one spectrum. Candidate membership is unchanged.

GO only if:

- Pooled delta `>= +0.003`.
- Positive in 4/5 folds and at least two panels.
- Promotion precision `>= 0.50`.
- At least four net correct promotions per 500 molecules.
- Rank-1 harm `<= 0.005`.
- Candidate-set hash is identical before and after.

Otherwise kill FCLC permanently without another threshold sweep.

### Socket 1 branch after `S16b/S16c2`

Define:

```text
B = S16b - 0.521
C = S16c2 - 0.521
```

- **GO:** `B >= +0.004`, `C >= B - 0.002`, and a local S17+Socket1 replay improves PubChem Top-100 by `>= +0.002` with positive paired lower bound and no Rank-1 harm. Graft only Socket 1 into the PubChem MS2 component, before ICE+GL.
- **HOLD:** `0 < B < +0.004`; do not spend a scoring submission without the local replay.
- **KILL:** `B <= 0`, `C < B - 0.004`, local delta `< +0.002`, or no score by **Dec 9 23:59 UTC**.
- Never include Socket 2/VT: `S16a=-0.011` is a terminal result. `S16c2` informs interaction only; it does not reopen VT.

---

## 3. Day-by-day schedule and submission allocation

Hard rules: user approval before every scoring submission; operational hidden-rerun ceiling **8.5 hours**; no new method after **Dec 12 23:59 UTC**; maximum **two new private datasets**.

| Date, UTC | Execution | Scoring action |
|---|---|---|
| **Dec 6 evening** | Verify S17-v5 receipt: no fallback, D2 `emb=True`, DNX hashes, truthful smoke, zero-weight parent parity. Lock Multi-FP/adduct audit. Confirm team merger status. | **0 new submissions** |
| **Dec 7** | Train H1-MultiFP seed 42; run Val1000, Fold0, NP250, Outer Cell 10 replay. Prepare H1b. Entry/merger deadline is **23:59 UTC**. | **Shot 1: S17-v10**, only after clean receipt and approval |
| **Dec 8–9** | Train and gate H1b; integrate one or both upstream models; package at most two private datasets; full end-to-end T4 smoke. If S17 `< 0.526`, revert champion branch to S12b. | **Shot 2: S18 upstream champion**, Dec 9 |
| **Dec 10–11** | Build 2,400-molecule OOF; train S2-v3; run H4s, FCLC, and conditional Socket 1. Combine only components passing their local gates. | **Shot 3: S19 gated fusion**, Dec 11 |
| **Dec 12–13** | Score one materially different hedge. Freeze code/data at **Dec 12 23:59**; only validation, selection, and emergency repair afterward. Operational selection freeze Dec 13 18:00. | **Shot 4: orthogonal hedge**; hold Shot 5 |
| **Dec 14** | No training or new features. Revalidate both finalists, runtime, hashes, Zero-NIST, and final-notebook path. Select final two by **20:00 UTC**. | **Shot 5 emergency only** |

Total planned: **four high-conviction scoring shots plus one emergency shot**, not five speculative attempts.

### Locked final-two portfolio

1. **Primary Gold candidate: `S19-G`**  
   S17 full-prior path + H1-MultiFP + H1-DreaMS-MultiFP + only the locally proven S2-v3/H4s/FCLC/Socket-1 components.

2. **Orthogonal hedge: `S18-H`**  
   Same tested upstream neural representation, but source-blind/low-prior, KEEP1/TailLock, no H4s leader unlock, no Socket 1, and no additional document/popularity overlay.

If `S18-H` is below `0.535` after scoring, replace it with the best of scored `S12b` or `S14c`. Never select two variants of `S19-G`.

---

## 4. Honest LB forecast and risk register

| Candidate | Conservative | Central | Stretch | Interpretation |
|---|---:|---:|---:|---|
| **S17-v10** | **0.529** | **0.536** | **0.542** | Better than S12b, but not yet Gold |
| **S18 + both upstream** | **0.532** | **0.540** | **0.549** | Lower Gold only if transfer is favorable |
| **S19 + calibrated fusion** | **0.535** | **0.545** | **0.554** | Central lands at the lower Gold boundary, not above it |

Against a live gold line of **0.543–0.550**, the honest decision estimate is:

- **40–50%** probability that S19 reaches the lower Gold boundary.
- **15–25%** probability that S19 reaches `0.550+`.
- Gold is a credible target, not the central guaranteed outcome.

Principal risks:

- **S17 public/private transfer:** Local candidate gains can disappear after fixed fusion weights; central remains `0.536`.
- **H1 representation risk:** The 99.96% adduct fix helps conditioning, but Multi-FP is not proven to add `+0.004` downstream.
- **H1b overlap:** DreaMS is already used in the PubChem path; if the new adapter is too correlated, it fails the incremental gate.
- **2,400-molecule OOF power:** A single Rank-1 correction is large; `+0.004` is close to the credible resolution limit.
- **LB noise:** One public Rank-1 flip is roughly `1/125 ≈ 0.008`; do not chase deltas below `0.004`.
- **Runtime/compliance:** The current S17 path is already long; every addition must preserve the 8.5-hour rerun ceiling and Zero-NIST provenance.

---

## 5. Eight mandatory pre-submit guards

1. **Adduct and mass invariant:** canonical alias coverage asserted; `adduct_mass` yields zero NaN and zero infinity on every test spectrum; forward/reverse neutral-mass error `<1e-12`; all seven visible-test spellings map; hidden-path assertions fail closed.
2. **Zero-weight no-op parity:** H1, H1b, S2-v3, H4s, FCLC, and Socket-1 weights set to zero must reproduce the parent submission **byte-for-byte by SHA-256**. Any difference is FAIL.
3. **T4 numerical contract:** log `autocast=torch.float16`; enforce `attn_fp32=True` and FP32 Fourier, softmax, normalization, and neutral-mass operations. Require FP32/FP16 logit and embedding cosine `>0.99999`, all scores finite.
4. **Official identity contract:** confirm `rdkit==2026.03.3`; apply `RemoveStereochemistry → TautomerCanonicalize → InChIKey[:14]`; every emitted candidate has a unique, nonempty metric key; no tautomer duplicates.
5. **Rank-1 displacement audit:** report changed molecules, good/bad flips, promotion precision, and Rank-1 harm on NP250, Fold0, and P_HARD. Hard maximum harm is `0.005`; global rank matching is forbidden.
6. **Strict Zero-NIST:** verify SHA/license manifests for every attached model, dataset, and generated artifact; reject NIST, METLIN derivatives, un-attributed simulator weights, or any undocumented source.
7. **Hidden-rerun execution:** force the competition-rerun path; reject cached smoke outputs; total runtime `<8.5h` with at least 45 minutes recovery margin; every stage performs atomic fallback to the last valid parent submission.
8. **End-to-end path integrity:** exact test IDs and row order; 1–25 valid nonempty SMILES per molecule; candidate sets frozen where required; nonzero application counts for new channels; no missing-asset fallback; retain receipts for D2, DNX, H1, H1b, S2, FCLC, and Socket 1.

---

## 6. Final skill/plugin verdict

- **Inventory is exhausted.** The audit covered **51 Gemini `SKILL.md` files and 10 Codex skills**; most are authentication, literature, utility, or duplicate packaging. The relevant mechanisms reduce to mass-spec chemistry, RDKit/adduct validation, Kaggle producer–consumer engineering, and cross-fitted validation/ranking.
- **Useful mechanisms were extracted and tested:** adduct chemistry, RDKit identity, DreaMS, FIORA, MIST, ICE/GL, DreaMS-NX, fingerprint models, MDE/bootstrap/FDR, and submission portfolio controls.
- **Remaining plugin hypotheses are closed:** MAGMa, NLxSMARTS, pH 7.4, ArcFace K=3, global rank matching, H5 identity repair, STRAT/R1R/R1N/AN2W/SDR/DreamFuse/dn_insert, and the guarded-overlay family. `pool_meta.key` has **0.00% mismatch** against the official score key.
- **Skill mining has reached diminishing returns.** No installed plugin supplies another credible Gold-unlocking model. The remaining edge is exclusively disciplined upstream representation training — H1-MultiFP, DreaMS-backed Multi-FP orthogonality — followed by cross-fitted, calibrated fusion with ruthless kill gates.

**Sign-off requested:** approve Wave 11’s two upstream models, Wave 12’s gated fusion pipeline, the four-plus-one submission budget, and the `S19-G` / `S18-H` endgame pair. The sole pre-execution blocker remains the clean S17-v5 smoke receipt; scoring remains forbidden without explicit approval for each shot.