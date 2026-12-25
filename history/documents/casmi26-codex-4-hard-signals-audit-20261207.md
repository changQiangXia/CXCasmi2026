# Hostile Independent Audit — Enveda CASMI 2026 “4 Hard Signals”

**Bottom line:** None of the four signals earned an unqualified `SURVIVED`. Signals 1 and 2 contain real mechanisms but are materially overstated. Signal 3’s actionable “14 new structures” claim is an identity-key artifact and should be rejected. Signal 4 is false as an “all four are dead everywhere” claim, although the two S22 models are valid production kills.

All checks were read-only with `.mamba-repro312/bin/python`. No production code, checkpoints, submissions, or experiment artifacts were modified.

Audited artifact hashes include:

| Artifact | SHA-256 |
|---|---|
| `np250_pubchem_top100_scores.parquet` | `b256e4441bf52b411929e4f2fa94735b9efcee70fdf3fd05d70a44eca18e650e` |
| `enp231_top100_d2_fresh.parquet` | `a7bba2a99d7af580ab7bb9151ded9a58242cee43f400746098182822cc3372cf` |
| `enp231_top100_dnx.parquet` | `9999b63b5e9ca9efd67ccf8fcf11af2a600163bf7c1d1ef30a1ad7bf9e3993a8` |
| `cohort_a_np250.parquet` | `0096deed44f3f44390a9d80d9daded8f57360a298a3689185d9f40ebd301ff88` |

## 1. Executive Verdict Table

| Signal | Strict verdict | #1 reason |
|---|---|---|
| **H1: KEEP1/F7a tail rescue and V66AG Class-3 recovery** | **PARTIAL / CAVEATED** | The rescue is real: corrected Class-3 replay raises R@25 from `99/250` to `197/250`, MRR `+0.02961`, `98W/0L`. But the model-selection blindness claim is false, `KEEP12` does not exist, `F7a` only preserves Top-12 membership rather than locking ranks 1–12, and Class-2 loses one truth. |
| **H2: D2 + DNX complementarity at near-zero cost** | **PARTIAL / CAVEATED** | Complementarity survives on Top-100 and the sealed20 split, but the headline `0.7700→0.8011–0.8025` is checkpoint-selected development performance; fusion-vs-D2 on the 231-molecule Top-100 has a CI crossing zero; the `truth_pop0` evidence is invalidated by a stronger matched control; and adding D2 is a separate 121.6M-parameter backbone pass, not free. |
| **H3: KeithTyser N3 adds approximately 14 useful structures** | **FALSIFIED** | Fifteen of the 19 “missed pool” molecules are already in V66AG’s 105.9M tier. All 19 official scorer keys are in the 710k pool. N3 adds only four sub-150-Da identities, all in the pool, and official-key coverage is `247/250`, not `248/250`. |
| **H4: All four candidate families are genuine kills** | **FALSIFIED** as “all dead everywhere”; S22 portion survives | F3 and F4 are positive on `cb` when F2 is off: average marginals `+0.003678` and `+0.003512`, respectively. F4 is not even the same endpoint across panels. The S22-Fwd/IsoSet failures are real and independent of the stale-D bug. |

## 2. Deep Forensic Findings

### Hard Signal 1 — KEEP1/F7a rescue and V66AG Class 3

#### 1.1 Top-100 score provenance and alignment

The base file [np250_pubchem_top100_scores.parquet](/root/autodl-tmp/enveda-casmi-2026/experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet) has `23,064` rows, `231` molecules and `216` truth rows. The two extra per-molecule short rows are incomplete 66/98-candidate Top-100 lists rather than complete 100-row lists.

The fresh D2 scores reproduce the central ranking metrics:

| Arm on current 231-molecule Top-100 | MRR@25 | R@25 | Top-1 |
|---|---:|---:|---:|
| stale `dreams_fp_D` | `0.41478` | `186/231` | `63/231` |
| fresh D2 | `0.46009` | `193/231` | `75/231` |
| DNX | `0.39709` | `193/231` | `52/231` |
| `z(D2)+0.5z(DNX)` | `0.47767` | `199/231` | `78/231` |

The apparent stale-D bug is therefore genuine at metric level.

However, provenance and bit reproducibility are poor:

- There is no checked-in producer for [enp231_top100_d2_fresh.parquet](/root/autodl-tmp/enveda-casmi-2026/experiments/cv4_enp231_s22/scores/enp231_top100_d2_fresh.parquet). Repository-wide search and shell-history search found no writer.
- The file was created at `2026-12-07 15:19:44`, after the factorial report was generated at `14:42:35`.
- Compared with the 5,775-row `enp231_d2.parquet`, all 5,775 `(molecule_id, smiles)` keys overlap, but `850/5,775` raw scores differ on `34` whole molecules. Maximum absolute difference is `498.75`; within-molecule score Spearman still averages `0.99535` and minimum `0.85692`.
- A fresh read-only D2 recomputation produced MRR `0.46198`, R@25 `193/231`, versus fresh-file `0.46009`, `193/231`. Raw scores did not reproduce bit-for-bit, but aggregate ranking did.
- DNX old Top-25 versus fresh Top-100 differs on `1,375/5,775` rows across `55` molecules; mean within-molecule Spearman is `0.99137`, minimum `0.71644`. DNX has a real producer at [score_enp231_dnx_top100.py](/root/autodl-tmp/enveda-casmi-2026/scripts/score_enp231_dnx_top100.py:38).

I found no key or row-order misjoin. I did find unresolved BF16/GPU raw-score instability and missing provenance. The D2-fresh artifact is rank-plausible, but not qualified for exact threshold-sensitive replay without a deterministic writer and parity receipt.

The checked-in factorial evaluator was never updated. It still creates the D2 union from the stale `dreams_fp_D` column at [eval_factorial_7f_codex_supervised.py](/root/autodl-tmp/enveda-casmi-2026/scripts/eval_factorial_7f_codex_supervised.py:983). The DNX diagnostic gate also still uses stale D2 at [score_enp231_dnx_top100.py](/root/autodl-tmp/enveda-casmi-2026/scripts/score_enp231_dnx_top100.py:57). Any source-level rerun today reproduces the old bug; the repair exists only as an ad hoc artifact.

#### 1.2 Exact-row blindness is real; model-selection and chemistry blindness are not

The exact-row audit is clean:

- All `231/231` Top-100 molecules and all `250/250` Enveda molecules are in D2’s `np` holdout.
- D2 train overlap is `0`.
- The DNX expanded holdout contains `5,350` pool rows; its clean negative pool is `705,351`.
- For all `216` present truths, target identifiers are in the holdout, target SMILES are absent from the clean pool, and DNX training-positive overlap is zero.

The stronger “100% blind” interpretation fails:

- D2 was checkpoint-selected on `np-dev` and `nplib`; the code explicitly validates against the `np` fold at [train_dreams_fp.py](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/d2/dreams_ft/train_dreams_fp.py:106), and checkpoint saving occurs on the best validation score at line 256. The prior audit already identified NP250 as the `np-dev` checkpoint-selection set at [casmi26-codex-round5-audit-20261206.md](/root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-round5-audit-20261206.md:46).
- DNX adapter training excludes the NP/Fold0 lockbox, but every DNX adapter sits on the D2-selected backbone. The adapter is exact-row blind for NP; the representation inherited checkpoint-selection exposure.
- The chemistry is not scaffold-disjoint. Against the 270,304 D2 training structures:
  - median nearest ECFP Tanimoto to a training structure: `0.873`;
  - `170/216` truths have nearest neighbor ≥ `0.8`;
  - `75/216` ≥ `0.9`;
  - `11/216` ≥ `0.95`;
  - none ≥ `0.99`;
  - `158/216` share an exact Murcko scaffold with a D2 training structure.
- `206/216` present truths overlap MassSpecGym.

Thus “zero exact-key leakage” survives; “100% unseen chemistry/selection” does not.

#### 1.3 F7a rescue is real, but KEEP1 and KEEP12 claims are wrong

The exact no-F5 reconstruction using fresh D2 produces:

| Fresh operator, KEEP1 | MRR | R@25 | Δ from F2-only KEEP1 | Bootstrap CI | W/L |
|---|---:|---:|---:|---|---:|
| D2 + F7a | `0.43664` | `195/231` | `+0.00838` | `[+0.00305,+0.01420]` | `24/9` |
| DNX + F7a | `0.43984` | `196/231` | `+0.01106` | `[+0.00447,+0.01846]` | `26/6` |

The DNX result independently reproduces the checked-in value `0.43984`, `+0.01022` versus the `0.42961` base at [factorial_7f_codex_report.json](/root/autodl-tmp/enveda-casmi-2026/experiments/cv4_enp231_s22/factorial_7f_codex_report.json:30275).

But the “zero R1..R12 risk” claim is not the implemented rule:

- F7a preserves the *membership* of baseline slots 1–12 at [eval_factorial_7f_codex_supervised.py](/root/autodl-tmp/enveda-casmi-2026/scripts/eval_factorial_7f_codex_supervised.py:274).
- It then reranks candidate positions 2–25 at line 510. Baseline ranks 2–12 may move.
- There is no `KEEP12` implementation anywhere in the repository. The claimed `KEEP12 +0.00424` has no reproducible source artifact.
- Literal rank-1 locking is real: `final_idx` keeps candidate zero first.

KEEP1 is not a Pareto improvement:

- On fresh enp231, allowing ranks 1–12 to move improved the same D2+F7a operator by `+0.00952`; rank 1 itself did not change.
- For DNX+F7a, allowing everything to move improved MRR by `+0.01383`; rank 1 also did not change.
- On `cb`, the opposite occurs. D2 KEEP1 beats unrestricted reranking by `+0.000788`, with three harmful rank-1 moves prevented; DNX KEEP1 beats unrestricted by `+0.002500`, preventing two harmful moves. A separate hidden Top-12 lock was slightly worse than locking only R1: `-0.000187` for D2 and `-0.000105` for DNX.

So KEEP1 is a risk-control device whose value depends on the incumbent and operator. It is not universally the best score and cannot be credited as a free gain.

#### 1.4 Real V66AG Class 2 and Class 3

The cohort is a genuine replay of `main_candidates.parquet`, not the obsolete pre-PubChem V66AG path. The generation code directly reads and writes those scenario rows at [run_clean_eval_baseline.py](/root/autodl-tmp/enveda-casmi-2026/scripts/run_clean_eval_baseline.py:60). However, absolute scores are optimistic because the source dataset states that the panel molecules are in the training file; the intended use is comparing rules, not estimating hidden absolute performance.

Exact cohort facts:

- Class 2, `structure_in_pool_no_reference`: all `250/250` truths are present; MRR `0.970641`, R@25 `1.0`, Top-1 `0.952`.
- Class 3, `structure_removed_from_pool`: only `99/250` truths remain; MRR `0.360533`, R@25 `0.396`, conditional MRR among the 99 present `0.910438`.
- All 99 Class-3 present truths have `pool_source=0`, the PubChem-tier source. The other 151 structures are removed by scenario construction, not lost because the ranker placed them below 25.

Both values are recorded at [baseline_scores.json](/root/autodl-tmp/enveda-casmi-2026/experiments/clean-eval-v1/baseline_scores.json:54).

A corrected scorer-key replay that restored the 15 omitted PubChem molecules produced:

| V66AG scenario after F7a-style first-12 membership preservation | Base | D2 | DNX | D2+0.5DNX |
|---|---:|---:|---:|---:|
| Class 2 MRR | `0.970641` | `0.970467` | `0.970467` | `0.970467` |
| Class 2 R@25 | `250` | `249` | `249` | `249` |
| Class 3 MRR | `0.360533` | `0.388606` | `0.386678` | `0.390145` |
| Class 3 R@25 | `99` | `191` | `191` | `197` |
| Class 3 W/L | — | `92/0` | `92/0` | `98/0` |

The Class-3 rescue is therefore strong and clean within this simulated PubChem-available population. It is not evidence for true Class-3b molecules absent from every database.

Class-2 has a real hidden downside: [FBWWXAGANVJTLU](/root/autodl-tmp/enveda-casmi-2026/experiments/clean-eval-v1/cohort_a_np250.parquet) has its truth at base rank 23 and loses it under the tail injection. That explains the one-molecule MRR loss and shows F7a is not “no downside.”

The existing real-V66AG “Socket 3” residual confirms this:
- All-250 Class-2 KEEP1 residual: `-0.00067`, `0/1` wins/losses.
- Dev80 Class-2 residual: `-0.00088`.
- Allowing rank 1 movement on `nospec truth_pop0`: `-0.01747`, `8W/13L`, 18 R1 changes.

KEEP1 prevents a disaster in that residual, but the residual itself does not improve Class 2.

### Hard Signal 2 — D2 + DNX complementarity and “near-zero” cost

#### 2.1 The 1,720 figure is checkpoint-selected development performance

The two summaries report:

| Seed | `macro_d2` | Selection metric `macro_fuse05` | Reported `macro_fuse10` |
|---|---:|---:|---:|
| seed42 | `0.76995` | `0.79410` | `0.80106` |
| seed1337 | `0.76995` | `0.78901` | `0.80247` |

Sources: [seed42 summary](/root/autodl-tmp/enveda-casmi-2026/experiments/dreams-nx/s1_15k_seed42/summary.json:37), [seed1337 summary](/root/autodl-tmp/enveda-casmi-2026/experiments/dreams-nx/s1_15k_seed1337/summary.json:37).

These are not clean held-out estimates:

- `best_val` is chosen by `macro_fuse05` at every evaluation step, and the checkpoint is saved only when that metric improves at [train_dreams_nx.py](/root/autodl-tmp/enveda-casmi-2026/scripts/train_dreams_nx.py:786).
- The configured “1,720 molecules” are actually up to `800` nplib + `500` syn + `300` plusk + `120` twin **query groups**, not 1,720 necessarily unique molecules. Construction is at [train_dreams_nx.py](/root/autodl-tmp/enveda-casmi-2026/scripts/train_dreams_nx.py:273).
- These same capped validation groups select the checkpoints. The reported `0.8011–0.8025` is therefore optimistic selection-set performance.
- It also uses F10 while selection used F05; the fact that F10 is higher is not an independent confirmation.

The stricter evaluation is better:

- Dev80, `N=1,501`: D2 `0.73800`, D2+0.5DNX `0.75622`, `+0.01823`, CI `[+0.01091,+0.02562]` at [s1_15k_ens2_dev80_report.json](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/s1_15k_ens2_dev80_report.json:274).
- Sealed20, `N=377`: D2 `0.77343`, D2+0.5DNX `0.78760`, `+0.01417`, CI `[+0.00034,+0.02829]` at [s1_15k_ens2_LOCKBOX_sealed20_report.json](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/s1_15k_ens2_LOCKBOX_sealed20_report.json:274).

This is the strongest surviving evidence for complementarity.

The candidate universe is also not random: it is every pool structure in the ±10 ppm mass window, with per-molecule ranking in [train_dreams_nx.py](/root/autodl-tmp/enveda-casmi-2026/scripts/train_dreams_nx.py:510). That is a relevant retrieval setting, but not a general random-candidate benchmark.

#### 2.2 The Top-100 complement is smaller than the headline and not 95% clean over D2

On the 231-molecule Top-100:

- Fusion over D2: `+0.01758`; paired bootstrap CI `[−0.00377,+0.03833]`; `56W/34L`.
- R@25 improves by six molecules, `193→199`.
- Fusion over DNX is decisive at `+0.08058`, but that mostly says D2 is the stronger backbone, not that DNX contributes reliable residual value.

So the claim “one is not merely replacing the other” is directionally supported, but the incremental DNX-over-D2 effect misses a strict two-sided/one-sided 95% gate on this panel. It is a conditional complement, not a clean universal one.

#### 2.3 `truth_pop0` is not a popularity-blind test

The full-window code does not zero all popularity. It zeroes `prior_v10` only on the truth row while decoys retain real popularity:

- [eval_dreams_nx_fullwindow_np250.py](/root/autodl-tmp/enveda-casmi-2026/scripts/eval_dreams_nx_fullwindow_np250.py:244)
- [verify_dreamsfp_np250_fullwindow.py](/root/autodl-tmp/enveda-casmi-2026/scripts/verify_dreamsfp_np250_fullwindow.py:382)

This creates a deliberately truth-penalized score, not a zero-popularity environment.

The matched control destroys the DNX-specific interpretation:

| Dev80 `truth_pop0` | Weight 0.25 | Weight 0.40 |
|---|---:|---:|
| D2-only baseline | `0.23242` | `0.23242` |
| D2 + DNX | `0.33945` | `0.37217` |
| D2 + normalized base-score control | **`0.35785`** | **`0.39597`** |

Sources: [DNX values](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/s1_15k_ens2_dev80_fullwindow_report.json:465), [matched control](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/s1_15k_ens2_ctrl_dev80_fullwindow_report.json:438).

The control beats DNX by about `+0.0184` at weight 0.25 and `+0.0238` at weight 0.40. In the `truth_pop0` production gate, the control also beats DNX:

- DNX low-pop dbdrop: `0.38775`
- base-score control: `0.40365`

Therefore the reported `122W/8L` jump is real arithmetic on a broken stress test, but it is not evidence that DNX discovered a unique anti-popularity mechanism. The matched control explains more of the same jump.

DreamsNX itself does not ingest popularity: its inputs are the 2,048-d spectrum embedding and candidate fingerprint, as implemented at [train_dreams_nx.py](/root/autodl-tmp/enveda-casmi-2026/scripts/train_dreams_nx.py:75). The defect is the evaluation and prior interaction, not an explicit `log_substances` feature in the adapter.

#### 2.4 Why `v10_prior` falls, and what it means

On all 250 full-window molecules, the `v10_prior` score is close to saturated and fragile:

| D2 weight | MRR | Δ | W/L |
|---|---:|---:|---:|
| 0 | `0.96480` | `0` | — |
| 0.50 | `0.96090` | `−0.00390` | `1/5` |
| 1.00 | `0.95772` | `−0.00708` | `2/6` |
| 2.00 | `0.95170` | `−0.01310` | `2/8` |

Source: [np250_d2_nx_fullwindow_report.json](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/np250_d2_nx_fullwindow_report.json:306).

D1 also lowers it to `0.96324`. On dev80, DNX at weight 0.40 lowers it to `0.95226`. The control is worse still at high weight.

This means the real-popularity/Class-2 region is already dominated by the documentation prior. Any unconditional extra fingerprint perturbation has little upside and can break correctly ranked tails. `KEEP1` protects only the leader; it does not protect prior-calibrated ranks 2–25. The production implication is to disable global D2/DNX reranking when real popularity is strong and permit it only under the existing weak/popularity gates.

#### 2.5 “Near-zero extra inference” is false at the bundle level

The live V66AG main engine already computes a DreaMS-family feature model: `fe_D.pt`, a 60-peak DreamsFP D1 checkpoint listed at [MANIFEST.json](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/MANIFEST.json:82). The PubChem channel already runs FPNet A+B+fold0 at [frozen_0465_code.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/frozen_0465_code.py:599).

D2 is a separate 121.56M-parameter, 486 MB, 100-peak transformer checkpoint. It is not the same pass as D1.

The actual T4 receipt is `11.89s / 12 molecules` for D2, FP16 with FP32 attention, at [000-wave10-pc-runner-d2-receipt.json](/root/autodl-tmp/enveda-casmi-2026/remote_outputs/s17_v10_v5_smoke/000-wave10-pc-runner-d2-receipt.json:16). Linear 400-molecule extrapolation is about `6.3 minutes` for D2. The two-seed DNX stage then takes `4.34s / 12`, about `2.4 minutes` for 400, after D2 embeddings exist, at [000-wave10-pubchem-receipt.json](/root/autodl-tmp/enveda-casmi-2026/remote_outputs/s17_v10_v5_smoke/000-wave10-pubchem-receipt.json:24).

Thus:

- DNX after D2 is genuinely cheap.
- D2 itself is not free.
- At least roughly 9 minutes and a second large transformer pass are added before candidate fingerprinting and integration.
- On this RTX 4080, D2 over all 250 panel molecules used `0.99 GB` maximum allocated and `1.20 GB` reserved in BF16. No T4 peak-memory receipt exists, so T4 VRAM remains unproven, although 16 GB is unlikely to be the limiting factor.
- RAM for mass-window mmap, RDKit candidate parsing, and worker processes also lacks a recorded T4 receipt.

### Hard Signal 3 — KeithTyser 94.3M N3 coverage

#### 3.1 The reported percentages are arithmetically true for stored-key matching, but use the wrong identity semantics

The script matches `InChIKey[:14]` as raw `S14` bytes at [eval_n3_keithtyser_recall.py](/root/autodl-tmp/enveda-casmi-2026/scripts/eval_n3_keithtyser_recall.py:88). The decoding itself is correct for the shipped `(94,275,722,) |S14` array.

It never applies the official competition scorer standardization. This matters: `16/250` Enveda stored `inchikey14` values differ from their official scorer keys.

Official score-key coverage in KeithTyser is:

- `247/250`, not `248/250`.
- The three official keys absent are `CHERCCPWQNZOOH`, `MSUDDHFTWMZEIJ`, and `YLHIVIHHVKLKEI`.
- On `enp250_missed_pool19`, KeithTyser covers `16/19` by official score key, not `17/19`; one stored-key hit is a tautomer-standardization mismatch.

#### 3.2 `in_keithtyser_np_flag=0` and `in_keithtyser_lotus=0` are not evidence

The quarantine directory contains only:

- `pc_ik14.npy`
- `fingerprint_index.py`
- `fp_index_meta.json`

There are no `pc_np.npy` or `pc_lotus_refs.npy` files. The script sets missing arrays to `None` at [eval_n3_keithtyser_recall.py](/root/autodl-tmp/enveda-casmi-2026/scripts/eval_n3_keithtyser_recall.py:50), then filters `>0` at lines 135–136. The zeros mean “data unavailable,” not “not NP” and not “no LOTUS references.”

#### 3.3 `enp250_missed_pool19` is a misnomer and is driven by a producer bug

The definition is simply “stored Enveda key minus molecules appearing in the Top-100 table,” at [eval_n3_keithtyser_recall.py](/root/autodl-tmp/enveda-casmi-2026/scripts/eval_n3_keithtyser_recall.py:55).

The Top-100 producer filters stored `inchikey14` against panel scorer keys and later filters `pc["molecule"]` against stored keys:

- [exp_bet1_np250_top100_rescore.py](/root/autodl-tmp/enveda-casmi-2026/scripts/exp_bet1_np250_top100_rescore.py:71)
- same producer at line 81.

Consequences:

- `16/19` have changed stored-to-scorer keys.
- `15/15` changed-key molecules that are above 150 Da already have PubChem windows and truth rows, but are excluded from the generated table.
- The remaining four molecules are below the 150-Da lower bound of the native 105.9M tier.
- A corrected in-memory table has `246` molecules and `230` truth rows, versus the current `231/216`.

This is not “19 molecules missed by PubChem.” It is mostly one stored-key/scorer-key join bug.

#### 3.4 Fifteen of 19 are already in V66AG’s 105.9M tier; all 19 are already in the pool

Direct scan of `pubchem_tier__pc_mass.npy`, `pc_off.npy`, and `pc_smiles.npy` found:

| Population | Result |
|---|---:|
| “missed pool 19” present in native 105.9M PubChem tier by official score key | **15/19** |
| Four absent from native tier | `CKLJMWTZIZZHCS`, `FJKROLUGYXJWQN`, `FSASIHFSFGAIJM`, `LOIYMIARKYCTBW` |
| These four precursor/true masses | about `133–149 Da` |
| All 19 present in the 710k v2 pool by official score key | **19/19** |

N3’s `in_v66ag_v2_pool_or_dg=3/19` is therefore also a stored-key artifact. The real pool overlap is `19/19`.

Among official scorer keys, KeithTyser adds four identities over the native 105.9M tier, but all four are sub-150-Da structures and all four are already in V66AG’s pool. For a Class-3 simulation that explicitly removes pool structures, using N3 to reinsert them is not new chemistry discovery.

The JSON result at [n3_keithtyser_recall_audit.json](/root/autodl-tmp/enveda-casmi-2026/experiments/cv4_enp231_s22/n3_keithtyser_recall_audit.json:14) should be relabeled `top100_keyjoin_missed_19`; it cannot support “14 new structures.”

#### 3.5 T4 assessment

The identity array alone is 1.3 GB locally, but the full asset is `41.8 GB` compressed and roughly `120.6 GB` as fingerprints, per [casmi26-codex-public-resources-dec7-audit-20261207.md](/root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-public-resources-dec7-audit-20261207.md:112).

It is not a usable next-step for the T4 notebook without an offline mass-partitioned candidate builder. It is a retrieval-index engineering project, not a ranking improvement:

- no spectra;
- no learned model;
- no direct candidate generation implementation in the current workspace;
- no evidence of useful official-key additions in the hidden-relevant mass range.

For this deadline, it is a dead-end unless an already-built, small candidate-view bundle is available.

### Hard Signal 4 — Are F3/F4 and S22 genuine kills?

#### 4.1 F3 and F4 are not “dead everywhere”

Read-only conditional marginals with **F2 forced off** give:

| Panel | F3 average marginal | F4 average marginal | Interpretation |
|---|---:|---:|---|
| `cb` | **`+0.003678`** | **`+0.003512`** | Both strongly positive in all 16 F2-off contexts |
| `hard` weak-release | `−0.000024` | **`−0.000958`** | F3 neutral, F4 harmful |
| `np1500` weak-release | `+0.000408` | `+0.000048` | Essentially neutral |
| `enp231` | **`−0.002332`** | **`−0.001113`** | Both negative on average |

The `cb` values are explicit in [factorial_7f_codex_report.json](/root/autodl-tmp/enveda-casmi-2026/experiments/cv4_enp231_s22/factorial_7f_codex_report.json:4304), with F3 `16/0/0` positive contexts and F4 `16/0/0`.

The existing verdict already says F3 is context-specific and F4 should be retained on `cb` at [casmi26-codex-factorial-7f-verdict-20261207.md](/root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-factorial-7f-verdict-20261207.md:12). Calling them “100% genuine kills” is inconsistent with the underlying report.

The stale-D bug cannot explain these F2-off effects because no D2/DNX candidate union or F2 signal is active.

#### 4.2 The antagonism did occur on np1500, not enp231

For `np1500` weak-release:

- D2: `I(F2,F4) = −0.00235`, 95% CI `[−0.00349,−0.00129]`, Holm `p=0`.
- DNX: `I(F2,F4) = −0.00355`, 95% CI `[−0.00485,−0.00231]`, Holm `p=0`.

On enp231, the D2 interaction is slightly positive and nonsignificant, while DNX is near zero. Thus the specific claim that F2×F4 antagonism appeared on `np1500` is correct.

There is another material inconsistency: F4 is not the same endpoint across panels.

- On `cb`/`hard`, F4 combines FRNet `0.55` with DreaMS-v3/v4/v5 scores in [eval_factorial_7f_codex_supervised.py](/root/autodl-tmp/enveda-casmi-2026/scripts/eval_factorial_7f_codex_supervised.py:337).
- On `enp231`, only `frnet` is supplied, so F4 is a different pure-FRNet endpoint at [eval_factorial_7f_codex_supervised.py](/root/autodl-tmp/enveda-casmi-2026/scripts/eval_factorial_7f_codex_supervised.py:1021).

Any pooled statement about “F4” is therefore a statement about a panel-dependent bundle.

#### 4.3 S22 failures are genuine, not a stale-D evaluation artifact

The score files merge one-to-one and I independently reproduced every reported standalone MRR exactly:

| Panel | S22-Fwd | S20-Fwd-s3 | S22-IsoIndep | S22-IsoSet |
|---|---:|---:|---:|---:|
| `cb` | `0.78997` | `0.82140` | `0.60908` | `0.60458` |
| `hard` | `0.78297` | `0.83076` | `0.57857` | `0.57456` |
| `enp231` | `0.34266` | n/a contaminated | `0.20425` | `0.20180` |

Sources: [cv4_s22_full_report.json](/root/autodl-tmp/enveda-casmi-2026/experiments/cv4_enp231_s22/cv4_s22_full_report.json:147), same file at line 220.

S22-only KEEP1 fusion is also not positive:

- enp231: `0.42905` versus `0.42961`.
- cb: `0.93157` versus `0.93169`.
- hard: `0.77479` versus `0.77617`.

S22 training explicitly excluded all 250 Enveda molecules and asserted no CV-v3 blind-holdout overlap at [train_s22_xphys_np.py](/root/autodl-tmp/enveda-casmi-2026/scripts/train_s22_xphys_np.py:65). Training history records `enp250_excluded: 250` at [train_history.json](/root/autodl-tmp/enveda-casmi-2026/experiments/s22-xphys-np384-s1/train_history.json:14).

The failure is OOD generalization/checkpoint selection, not stale-D or a candidate join bug. The model’s validation reached joint score `0.8236`, but CV4 reveals severe distribution shift.

The narrow surviving niches are:

- **F3:** `cb` only.
- **F4:** `cb` only, and its effect is not portable because the endpoint changes across panels.
- **S22-Fwd:** no credible current production niche; its reported high-mass subset changes are too small and unsupported.
- **S22-IsoSet:** no credible niche found.

## 3. Recalibrated Realistic LB Expectation on Top of `kozykappa 0.527`

The class mix below is an estimate used by the workspace, approximately `25% Class-1 / 35% Class-2 / 20% Class-3a / 20% Class-3b`, from [casmi26-codex-round8-gold-plan-20261206.md](/root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-round8-gold-plan-20261206.md:41). It is not official hidden-test information.

| Class | Expected D2/DNX effect | Reasoning |
|---|---|---|
| **Class 1** | `≈0.000` | KEEP1 and the `lib_max` guard prevent most changes. Socket-3 Class-1 gains were `+0.0003–0.0013` with only 0–1 wins, below decision grade. |
| **Class 2** | `−0.001` to `+0.004` | Tail injection on the known V66AG Class-2 panel is slightly negative (`−0.00017`, one truth lost); DNX F2 on clean45 was positive but small. Real popularity suppresses most FP-only gain. |
| **Class 3a: PubChem-present, pool-absent** | `+0.02` to `+0.03` MRR if the answer really enters the retrieval shortlist | Corrected replay: `0.36053→0.39015`; R@25 `99→197`. This is the only substantial surviving effect. |
| **Class 3b: absent from PubChem and pool** | `0.000` | D2/DNX only rescore candidates already supplied by FPNet/PubChem. They cannot invent an absent structure. |

Using the estimated class mix, the raw weighted opportunity is:

```text
0.35 × (~0.000) + 0.20 × (~0.030) + 0.20 × 0
≈ +0.006
```

That is before applying the distinction between known natural products removed from a pool and genuinely novel hidden molecules. A realistic 20–35% transfer of the Class-3a opportunity gives:

```text
+0.0012 to +0.0021
```

**Realistic graft expectation: `0.527 → 0.528–0.530` centrally, with a plausible optimistic band of `0.531–0.533`. Downside is approximately zero to `−0.001` if applied globally without class-aware gating.**

Do not translate the FP-only `+0.045`, DNX `+0.04`, or the destructive `truth_pop0` gains into an LB forecast. Those do not survive real popularity, Class-1 guards, and end-to-end merging.

## 4. Strict Next-Step Decision

### One clean validation experiment to run first

Name it **CV4.1 — identity-corrected, split-locked tail rescue**.

1. Build the official mapping

   ```text
   stored train.inchikey14
       -> chem.score_key(normalized_smiles)
       -> panel.molecule
   ```

   Use scorer keys for every candidate join, truth join, pool membership test, and `pool_source` association. The current mixed stored/scorer joins are the root cause of both the Top-100 omissions and N3’s false “new coverage.”

2. Rebuild the complete 250-molecule Top-100 table.

   Expected size is approximately `246` molecules with nonempty PubChem windows and `230` recoverable truth rows, not the current `231/216`.

3. Freeze one confirmatory split before looking at results.

   Use `s1_15k_ens2_LOCKBOX_sealed20` for general D2/DNX fusion evidence. For Class 3, require an answer absent from the 710k pool but present in the native 105.9M tier. Do not call removal of a known pool molecule a genuine Class-3b test.

4. Compare exactly these arms, with identical candidates and folds:

   | Arm | Purpose |
   |---|---|
   | Base 0.527, KEEP1 | Control |
   | D2 only, fixed weight | Strongest single foundation arm |
   | DNX only or two-seed DNX | Residual model |
   | D2 + 0.5 DNX | Complement hypothesis |
   | D2 + normalized base-score control | Tests whether any extra tail signal explains the gain |

5. Pre-register gates:

   - Fusion versus D2 on the sealed set: paired lower 95% CI `> 0`.
   - Overall end-to-end MRR gain: at least `+0.002`.
   - Class-1: no rank-1 loss and MRR change `>= −0.001`.
   - Class-2: no more than one truth loss and MRR change `>= −0.0005`.
   - Class-3a: at least `+10` net R@25 rescues and positive paired lower CI.
   - Exact candidate-set integrity and zero unintended rank-1 changes.

6. Run KEEP1 versus unrestricted rerank as a separate one-variable comparison. Do not introduce an invented `KEEP12` variable until it is actually implemented and pre-registered.

### Single highest-EV RTX 4080 bet

**Train three additional Stage-1 DNX adapters with the existing frozen D2 backbone, same targets, same clean exclusions, and identical recipe, then evaluate a five-seed ensemble.**

Why this bet:

- Each adapter is only `17.8M` parameters and about `71 MB`.
- The two current runs took approximately `1,078s` each, so three more seeds are roughly one hour on the RTX 4080.
- The current seeds choose different best steps (`7,500` and `15,000`) and disagree materially on domain behavior.
- DNX is the only branch with a positive F7a rescue and a positive sealed20 complement after D2.
- The experiment directly attacks seed variance and selection instability, which is the weakest remaining measurement problem.

Use a nested confirmation split and require five-seed fusion to beat two-seed fusion by at least `+0.003` on the sealed set with paired lower CI `>0`. Do not refit D2, choose new weights on the 231-molecule panel, or add popularity features.

### Do not spend time on

- Ingesting the 42 GB KeithTyser asset for this run. Its apparent 14-new coverage is a scorer-key bug.
- Another S22-Fwd/IsoSet training cycle. Both are OOD failures on the live-relevant panels.
- Global F3/FLARE or F4/FRNet stacking. Keep F3/F4 only inside the validated `cb` guard.
- Global D2/DNX on real-popularity data. The `v10_prior` degradation is consistent and reproduces across D1/D2/DNX.
- More `truth_pop0`-based endorsement. The matched control is stronger than DNX.
- Any new 7-factor/BH run before repairing the stored-key/scorer-key pipeline and wiring the fresh D2 file into code.
- More V66AG knob search. The existing public audit records 230 submissions/79 one-knob arms without breaking the ceiling, as summarized at [casmi26-codex-gold-gap-roadmap-20261207.md](/root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-gold-gap-roadmap-20261207.md:66).