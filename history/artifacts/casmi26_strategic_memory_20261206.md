# CASMI 2026 Persistent Strategic Memory (Updated 2026-12-09 03:46 CST)

## 1. Current Scoreboard, Permanent Red Line & Active Commits
- **Live Kaggle Leaderboard (2026-12-09)**: `#1 = 0.578`, `#2 = 0.575`, `#3 = 0.574`, `#20 = 0.546`, Public Verified Best (`sanpier`) = `0.531` (`+0.047` gap to #1).
- **PERMANENT NON-NEGOTIABLE RED LINE**:
  - **`Outer[7]` (`FROZEN_B64`) MUST remain 100.000% BYTE-IDENTICAL to live-verified `0.531` `S28b`** (`SHA f80acc5e...32610cf1`, `166,640 B`, stock `4.0h` `pc_runner.py`, untouched `Frozen[40]` & `Frozen[43]`).
  - Five straight submissions (`S28a / S28ab / S29a / S29b / S30a`) touching `Outer[7]` (`B1/B2`) hit the exact `0.510 (-0.021)` wall. NEVER cross this boundary again; ALL upgrades are strictly downstream (`Outer[37..44]`).
- **HARD USER APPROVAL RULE**: **`commit需要我的审批`** — NEVER run `kaggle datasets create/version`, `kaggle kernels push`, or `kaggle competitions submit` without explicit user approval!
- **Active Non-Scoring Kaggle T4 Smoke Commits (user-approved at 03:00 CST, `4/5` quota untouched)**:
  - Shared private dataset: `intoxicatinglips/casmi26-s33-meta` (`ready`, 8 clean files, `0` `.pyc`).
  - **Commit 1 (Primary)**: `intoxicatinglips/casmi26-s33b-pure0531-adaptive-r1` v1 (`975,721 B`, `cdx(max)` `GO`, `RUNNING`) — Untouched `0.531` `Outer[7]` + standalone downstream `Outer[37]` `D2+DNX` (`5.49s` / 400 mols, `max_abs_diff=0.0`) + `4xXPhys + 4PX OVF` + `BT-4 + S32 + S33-AdaptiveR1` (`W1 P1=+0.03447`, `cb +0.02083 5W/0L`, `np246_base_fp25 0.53277 12W/0L`).
  - **Commit 2 (Hedge/Ablation)**: `intoxicatinglips/casmi26-s32b-pure0531-l0-r2only` v3 (`975,749 B`, `r1_enabled=False` pinned, `RUNNING`) — Exact 1-factor ablation of `S33b`.

## 2. Frozen Zero-Leakage 3-World Rulers (STRICTLY READ-ONLY)
- **World 1 (`W1`)**: `cb` (120, real ICE/GL, `S33 = 0.9474`, `R@25 = 119/120`, `71.2%` loss in Rank-1), `hard` (500, `S33 = 0.8206`, `R@25 = 500/500`, `84.7%` loss in Rank-1), `np1500` (1,500, `S33 = 0.9129`, `R@25 = 1500/1500`, `84.9%` loss in Rank-1), `tof2k` (2,000).
- **World 2 (`CV4.2 np246`)**: [cv42_manifest.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/cv42_ruler/cv42_manifest.json) (SHA `7e2c71d1...`). `np246_base_fp25`: `S32 = 0.50838 -> S33 = 0.53277`, `R@25 = 197/246` (**`42.6%` loss in Recall@25** — `33` truths in Top-26..100, `16` outside Top-100; **`51.8%` in Rank-1**; only `5.6%` in Tail!). **NEVER evaluate `S20` on `np246`!**
- **World 3 (`CV5.0`)**: [cv50_top25_slates.parquet](file:///root/autodl-tmp/enveda-casmi-2026/experiments/cv50_ruler/cv50_top25_slates.parquet) (SHA `1ed49096...`, `n=1,097`). `S32 = 0.6054 -> S33 = 0.6245`, `R@25 = 857/1097` (**`58.3%` loss in Recall@25** — `~226/240` misses NOT even in `v2 pool`!). **NEVER evaluate `S20` on `CV5.0`!**

## 3. Falsified / Dead-End Ledger (DO NOT REPEAT)
- Upstream `Outer[7]` `B1/B2` (`0.510` wall), Card 1 naive slot-25 PC-tail (`+0.00067`), Card 3 `S33-CrossIso-v2` (`np246 -0.00013`), Card 4 naive Biosynthetic Editor (`np246 +0.00033`, shadow-only), Card 5 cross-formula 4-term physics (`-0.00072`), `FIORA-OS / Spec-Long / S19-H1P`, direct `2xS31` fusion (`-0.00120` over `S22`), global `KEEP1=False`, `lib_max>=0.825` unlock, micro-tuning `6P` / `tau` / `gamma`, adding ICEBERG reruns for negative-only `ICE-blind` (ICEBERG does not support negative mode).

## 4. Deep Structural Direction Map (16 New Directions — Archived 2026-12-09)
Full catalog & evidence: [casmi26-structural-directions-deepdig-20261209.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-structural-directions-deepdig-20261209.md) & [cdx_deep_structural_dig_reply.md](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s33_research/cdx_deep_structural_dig_reply.md).

### Overnight "Bold & Rigorous" Heavy Structural Routes (Local RTX 4080 32 GB + `cdx(xhigh)`)
1. **Heavy Route 1 — Recall@25 & Structural Universe Ceiling Breaker (`#16` Source-Coverage Matrix + `#2/#1` SIRIUS Formula-First Beam + `B1` Pure-Downstream Top-100 Deep-Tail Rescue)**:
   - Audit exact truth coverage of EVERY compliant catalog (`PubChem`, `LOTUS`, `COCONUT`, `NPAtlas`, `v2 pool`, `vt0`, `dreams_np`, `pubchemlite`) on the `240` `CV5.0` misses & `49` `np246` misses.
   - Pilot **SIRIUS 6.2.2 Formula-First Beam (`P(F | spectrum)`)** + formula-conditioned retrieval on `CV5.0` & `np246` misses, PLUS **SIRIUS Tree ↔ MAGMa 1.3 alignment (`#7`)**!
   - Build & falsify **Pure-Downstream Deep-Tail Rescue** (`Outer[38..43]`, zero `Outer[7]` touch!): rerank full `Top-100` union with our full multi-family stack into `Ranks 2..25` (unlocking the 33 missing `np246` truths & new formula-beam hits).
2. **Heavy Route 2 — Acquisition-Conditioned CE-Trajectory & Dual-Polarity Adjudication + Hard-Isomer Next-Gen Neural Scorer (`#4`, `#5`, `#13`, `DreamsNX Stage-2 / S34-DreamsCE-IsoX`)**:
   - Exploits the massive flattened physical signal (`353/400` multi-CE, `295/400` full `20/40/60 eV`, `97/400` dual-polarity!).
   - Phase A (fast 2h falsification): **Per-CE / Multi-Spectrum Adjudication + CE-Trajectory Hazard (`#4/#5`)**, **BT-4 Neighborhood Rank Matching (`#11`)**, **Global Sinkhorn Identity Assignment (`#10`)**, and **Regime-Conditional `ICE/GL` Calibrated LCB (`A1`)**.
   - Phase B (Heavy GPU Training on RTX 4080 32 GB): Train **`S34-DreamsCE-IsoX`** — Per-CE (unmerged `20/40/60 eV`) + Dual-Polarity + **Same-Formula Hard-Isomer Contrastive** scorer built on `DreamsFP-D2` (with unfrozen top transformer layers / CE trajectory encoder + RDKit functional-group / motif-conditioned neutral-loss / `el_head` features), strictly zero-leakage Tier-S (`0` IK14 / Murcko overlap with `CV42/W1/cb/np246/CV5.0`), gated by a strict 2k-step pilot before full training!
3. **Heavy Route 3 — `cdx(xhigh)` Co-Audit & Clean `S34` Candidate Staging**:
   - Every surviving breakthrough MUST pass 3-world zero-leakage gates, shuffle collapse, zero centrality shortcut, and ruthless `cdx(xhigh)` audit; stage locally (`< 990 KB`, untouched `Outer[7] == S28b 0.531`) ready for user's morning review & approval!


---

## 2026-12-09 Overnight Miracle Sprint Milestone (`S34-Pure0531-PoolRescue` + `S34-DreamsCE-IsoX v2`)
- **Official Approved Submissions (`PENDING` as of 07:26 CST, `2/5` daily quota UNTOUCHED)**:
  - `59564096`: `S33b-Pure0531-AdaptiveR1 v1` (T4 smoke 100% GREEN)
  - `59564098`: `S32b-Pure0531-L0-R2ONLY v3` (T4 smoke 100% GREEN)
- **Major Local Breakthrough Candidate Staged (100% LOCAL ONLY — ZERO Kaggle upload/push/submit pending user approval)**:
  - **`S34-Pure0531-PoolRescue` (`C2`: `min_margin=1.00, min_fams=3, req_4p_xp=True, max_replace=3, min_insert_pos=1, lib_max_cap=0.85`)**:
    * `Outer[7]` **100.000% byte-identical** to live-verified `0.531` `S28b`; `Outer[0..42, 44]` **100.000% byte-identical** to T4 GREEN `S33b`; `977,901 B < 990,000 B`, SHA `ad4ad288c1230f5813400916ab07cf5eacbaafba83aa99cdf5edae79c9c508fd`.
    * Local meta dataset `kaggle_datasets/casmi26-s34-meta/` (`5.93 MB`, `0` `.pyc`), ALL 14 external SHAs pinned directly in `Outer[43]` (including 909 MB `pool_fp.npy`, `s20_xphys_scores.py`, 2-seed `V10`, `V9`).
    * **3-World Zero-Leakage Results**: `cb` VETO `+0.00000 (0W/0L)`, `W1 hard` `-0.00080`, `np246_base_fp25` **`+0.02316 (0.53277 -> 0.55593, 28W/1L, +28/-0, 0 Rank-1 flips, CI[+0.0127,+0.0336])`**, `np246_d2_05dnx` strong arm **`+0.00889 (13W/3L)`**, real - shuf `>= +0.0172..+0.0192`.
    * **GPU E2E & Scale Parity (`400×25` real `test.parquet`)**: Net Pillar 1 `259.35 s`, Peak VRAM `868.2 MB`, `smoke12 = commit_dryrun_ok`, same-ckpt GPU max_diff `V10=0.000165`, `V9=0.000167`, `S22=0.000000`, `pool_fp / lotus_fp` `0/200` bit diffs, `BT-4 ref_index` 100% read-only.
    * **`cdx(max)` Final Adversarial Sign-Off**: `Binding Verdict: APPROVED (local staging sign-off only)` after closing all P0-1..P0-4 & P1 items.
- **Heavy Neural R&D Asset Archived (NOT bloated into S34)**:
  - `S34-DreamsCE-IsoX v2` 10k (`experiments/s34_research/v2_full_s42_10k/best.pt`): live unseen val **`macro=0.85880`** (`+0.0363` vs 15k DNX), `CV5.0` full `S33b` **`+0.00423`**, `tof2k +0.00165`, `np1500 +0.00048`; kept out of `S34` because `np246` full `S33b` was `-0.00008` and `cb` `-0.00026`.
- **Cleanly Falsified & Killed**: `#1` RANSAC adduct repair (`0/345` > 15 ppm in test.parquet), `#10` Sinkhorn R1 dedup (`0.5%` incidence), `el_head` aux, `A1` downstream ICE/GL reweight, `#11` Rank-Gauss/BT-4 gating.
- **Briefing Report**: `/root/autodl-tmp/enveda-casmi-2026/documents/casmi26-overnight-miracle-sprint-20261209.md`.


---

## 2026-12-09 (Night): `S34b` v2 Live LB (`0.531`) + Public-Intel Deep Code Study + `S35-V12-XL-2Seed` Breakthrough

1. **`S34b-PureS28b-PoolRescue-A` v2 Live Public LB**:
   - Submitted v2 (`intoxicatinglips/casmi26-s34b-pure-s28b-pool-rescue`, 100% GREEN T4 Commit Smoke) -> completed hidden-test evaluation in `7h 50m 43s`, **Public LB = `0.531`** (zero regression, exact tie with `S28b / sanpier 0.531`).
2. **Public-Intel Deep Code Audit (`experiments/public_intel_1209/public_intel_differential_report.md`)**:
   - Downloaded 40/40 top/unique public kernels (35 non-clones, 18 distinct families), live-fetched 21 Public LB scores: **ZERO public kernels beat `0.531`** (top ties at `0.531`; clickbait `exp500/kz535/e1-541` all crashed `0.285–0.459`).
   - Audited Dec 8–9 datasets: `jnliang/casmi26-scorers-training-code` (`CC0-1.0`, full V7/V9/V10/V11 code + `cv_excluded_train_inchikey14.csv`), `miaoyu` (`MetFrag-lite`), `sid0sid`, `develuse`. Hard-banned `heliosli/casmi26-regio-xl-ckpt` & `aideesis/casmi26-dn-model-v1` (no training code).
   - **Critical Forensic Leakage Discovery**: `jnliang/cv_excluded_train_inchikey14.csv` excludes only `202 / 246` (`159 / 197` R@25 hits) of `np246` (`44/246` were seen by `V9_CV/V10_CV`: `0.779–0.785` vs `0.401–0.417` on strictly unseen!). All fair comparisons MUST use **`np246 STRICT_0LEAK_202 (159 hits)`** + **`CV5.0 (n=1,097)`**.
   - **Experiment E1 Falsifications**: Cleanly killed `MetFrag-lite` in R2-25 (`np246 -0.00264 p=0.001`) and existing-scorer `C2` Rank-1 unlock (`np246 42.9%–60% prec`).
3. **Breakthrough Model — `S35-V12-FwdFrag-Contrastive-XL` (`31.56M` params, `d=512, 8 GINE + 4 GlobalAttn + 5 FragComp`, 20 atom-gated channels, Differentiable Stevenson's Rule, exact 3-mDa coalesced loss + gentle `iso_weight=0.025` hard-isomer contrastive polish @ steps `24k..36k`)**:
   - **Stage-1 4-Way 0%-Leak (`237,425` train mols, ZERO selection bias `final36k`)**:
     * `np246 STRICT_0LEAK_202 (159 hits)`: Solo **`0.44265`** (**`+0.02533` over `V10_CV = 0.41732`**, **`+0.04201` over `V9_CV = 0.40064`**, `+0.00778` over `puregen24k = 0.43487`); Ensemble `V9+V10+V12(w40) = 0.47064` (**`+0.03001` over `V9+V10 = 0.44063`**, `corr_v10 = 0.8481`).
     * `np246 STRICT_0LEAK_202` End-to-End vs `sanpier 0.531`: `e160 w=0.50` = **`+0.00213 (p=0.9800, 19W/6L, all 3 polarities positive)`**; `+ c2a 5/5 (SAME cap=15)` = **`+0.00584 (CI [+0.00052, +0.01431], p=0.9925, ALL246 +0.00504)`**; Shuffle Null `-0.01519 (p=0.0000)`.
     * `CV5.0 (n=1,097, 5 folds, 0%-leak)`: Solo **`0.64187` (new #1 solo & Top-1 `57.89%`)**; `2xS20 + V12 = 0.65354 (+0.00741)`; End-to-End `e160` KEEP1 **`+0.00140..+0.00166 (p=0.968, 5/5 folds positive)`**; `c2a 5/5` Veto-Precision: KEPT `61.9% (96W/59L)` vs VETOED `25.6% (10W/29L = 2.9:1 FP kill ratio!)`, net `+0.00348` vs Shuffle `-0.01451 (p=0.0000)`.
   - **Stage-2 100% Full-Train Refit (2 diverse seeds, `274,195` mols, exact zero-drift Stage-1 recipe, ALL `1,184` real `enveda-np-examples` spectra included)**:
     * `v12_xl_full_s42.pt` (`63.19 MB`, `gen=0.2011, iso_t1=0.712`, `sha256=3a8c2d4b1c8d8564b173bb8ab830ca918b296c1346742765cdd0933cae4e5e54`)
     * `v12_xl_full_s137.pt` (`63.19 MB`, `gen=0.1998, iso_t1=0.721`, `sha256=cbe97350cf1f7c61cea4958c754d314d25a19ebf7a8678ffdc74f6521b8e1400`, `seed_corr=0.9455`)
   - **Staged Ready for User Approval (NOT YET PUSHED/SUBMITTED)**:
     * Dataset: `/root/autodl-tmp/enveda-casmi-2026/datasets/casmi26-s35-v12-xl/` (`intoxicatinglips/casmi26-s35-v12-xl`)
     * Notebook: `/root/autodl-tmp/enveda-casmi-2026/notebooks/submission/casmi26-s35-v12xl-2seed/casmi26-s35-v12xl-2seed.ipynb` (44 cells, pure `S28b` base, 25 clean `dataset_sources`, all 4 local E2E suites PASS: 400×25 in `76.9s`, peak VRAM `319.4 MB`, projected T4 `~4.5 min`, `0` NaN, per-molecule 5/5 + 4/4 fallback verified, `cdx(max)` conditions 100% closed -> UNCONDITIONAL GO).


## 2026-12-10 Overnight Sprint (`S35` Live Results + `S36` Co-Design & Stage-1 Audit)
1. **Live Submissions (`S35a v3` & `S35b v3` — BOTH COMPLETE, PUBLIC LB = `0.531`)**:
   - Fixed 1-line Commit Smoke assert bug (`len(_cs) >= 2 and _qrows.get(_m)` filtering 388 `["C"]` dummy rows in Commit Smoke).
   - Both passed T4 Commit Smoke 100% GREEN (`12/12` scored & fused, `0` NaN, `369 MB` VRAM, `6.05–6.89s`, exact SHA-256 match, `c2a` & `v66ag` proofs clean) and were submitted `2026-12-09 23:12 UTC` (`5/5` fresh daily quota preserved for `2026-12-10 UTC`):
     * **`S35a v3`** (`ref 59623338`, pure `sanpier 0.531` + `2×S35-V12-XL-Full`, `w=0.50 e160 + c2a 5/5 cap=15`): **Public LB = `0.531`** (`7h 37m 41s`, complete `06:50 UTC`).
     * **`S35b v3`** (`ref 59623339`, `sanpier 0.531` + `S28b D6` + `2×S35-V12-XL-Full`): **Public LB = `0.531`** (`8h 20m 39s`, complete `07:33 UTC`).
   - **Live Leaderboard Snapshot (`2026-12-10 07:36 UTC`, `7,234` teams; `322` teams `>=0.532`, `1,328` at `0.531`)**:
     * `#53` `Say my name (heliosli)` = **`0.541`** (jumped overnight from `0.531 #582` -> `+0.010`!).
     * `#395` `Saner Turhaner (sanpier)` = `0.531` (`2026-12-10 00:10:54 UTC`).
     * `#469` `Mr.Liang (jnliang)` = `0.531` (`2026-12-10 00:03:20 UTC`).
     * `#733` `CHEN Xiang (intoxicatinglips)` = `0.531` (`2026-12-09 23:12:46 UTC`, flat in 4th decimal vs `S35a/S34b/S28b`).
   - **Strategic Confirmation — SCENARIO 2 TRIGGERED (`S35a/b == 0.531`)**: Even our strongest 0%-leak forward-fragmentation model (`V12-XL`, `+0.0253` solo over `V10`, `+0.00584` on `np246` e160+c2a) moves live Public LB by `< +0.001` when confined to `sanpier 0.531`'s `KEEP1=True` `e160` + `c2a cap=15` downstream slot. Breaking out of `0.531` into `0.535–0.545+` requires attacking structural levers outside the saturated `e160 R2-25` slot — NOT blindly stacking another `0.001` R2–25 forward-frag reranker.
2. **Zero-Leakage Falsification Ledger (`np246 STRICT_0LEAK_202` + `CV5.0 n=1,097`)**:
   - **F0 (Rank-Matching / Quantile-Normal Fusion)**: KILLED on both `np246` (`-0.00053..-0.00192`) and `CV5.0` (`-0.00028..-0.00257`, `1/5–2/5` folds); raw z-scores preserve genuine margins in small same-formula slates.
   - **D2 (T1 Strong-Upstream Recall Check)**: KILLED (`V66AG_sim` already rescues `23/28 = 82%` of `FPNet`-only `R26..100` misses into Top-25, `R@25=183/202, R@1=104/202=51.5%`).
   - **D4 (Strong-R1 Unlock Falsification)**: KILLED aggressive unlock on `STRONG_V66AG_Sim_R1` (`uncap z0.0 = -0.04552 p=0.001, 21.4% prec`; `z0.3..1.0 = 60–67% prec`); vindicated conservative `c2a 5/5 cap=15` (`100%` prec, `+0.00066..+0.00314`, shuffle `-0.00400`).
   - **Non-Forward Paradigms on `np246 STRICT202`**: `V13_v1` blind `Peak↔Atom` (`0.161`, killed @ 8k), `S33-CrossIso` 6-ch (`0.204`), `DreaMS-v5-FastGINE` 0%-leak `np192` (`0.246`, `corr_V12=0.237`, hurts `e160`), `V7CP` (`0.230`), `V11` (`0.283`) vs `V12-XL` (`0.443`). Exact-mass fragmentation physics is mandatory for 5-ppm same-formula regioisomer separation.
3. **`S36-V14-Depth3-28ch-XL` Stage-1 (`cdx(max)` Verdict D — 1-Variable Causal Physics Upgrade)**:
   - Built deterministic Depth-3/4 (`F<=256` unique masses, 28 atom-gated channels) physics engine (`src/s36_v14_physics.py`) + 274,195-mol cache (`data/s36_v14_frag_cache/`, `149.9s`, `0` fail, `max_mass_diff=0.0`, **`+8.85%` overall & `+9.14%` `MW>=650` theoretical peak coverage**).
   - Trained 4-way 0%-leak Stage-1 (`experiments/s36_v14_depth3_28ch_clean_s42/final_v14_ema.pt`, `31.58M`, `36k` steps, `167.2 min`, `gen=0.2409`, `c75=0.7249`, `ent=0.7395`).
   - **Dual-Ruler 0%-Leak Gate Audit (`final_v14_ema.pt`, zero selection bias)**:
     * `CV5.0 (n=1,097, 5 folds)` — **NEW #1 SOLO & DECISIVE PASS**: Solo `0.64697` (`+0.00509` vs V12 `0.64187`), Bagged OOF ENS (`w_hat=0.33`) `0.65683` (**`+0.00679`, CI `[+0.00076,+0.01343]`, `p=0.9865`, `5/5` folds positive**, shuffle `-0.02848`), E2E KEEP1 `+0.00175 (p=0.9990)`.
     * `np246 STRICT202 (n=202, 159 hits)` — **MIXED (E2E PASS, SOLO/PURE-ENS FAIL)**: E2E `e160 + c2a 6/6` positive on weak (`+0.00106, p=0.999`) AND `STRONG_V66AG_Sim_R1` (**`+0.00171, p=1.000`**), pairwise `50/50(V12+V14_bl75) = 0.45152 (+0.00887 vs V12)`, wins 4/5 slices (`pos_only +0.0305`, `MW<300 +0.0085`, `MW 450-650 +0.0107`, `MW>=650 +0.0055`), **lost only `MW 300-450 dual` (`-0.0517`)** leaving solo `0.42208 (<0.435)` and pure ENS4 `-0.00042`.
   - **Joint `cdx(max)` Verdict**: **CONDITIONAL HOLD (4/7 PASS, 3/7 FAIL -> NO Stage-2 refit / NO Kaggle push)**. Since Scenario 2 (`S35a/b == 0.531`) triggered, DO NOT spend another cycle just refitting `V14` into the saturated `e160 R2-25` slot — pivot to real structural ceiling breakers (upstream `V66AG` / Rank-1 / multi-engine disagreement / true candidate-pool & pre-fusion leverage).

---

## 9. `S37` Incubation & `S37a (S5_LOCKED)` Local Staging (2026-12-10, ZERO Kaggle Push/Commit!)

- **Public Intel Synthesis (`experiments/heliosli_study/heliosli_architecture_report.md`)**:
  - Audited `heliosli` (`0.531 -> 0.541 #53`), `cosmorin` (`0.532 #314`), and `jnliang` public code. Diagnosed exact `0.531` bottleneck: `sanpier 0.531` Cell 39 (`STRAT`) reverts `e160` on `weak` AND Cell 41 (`C2`) ONLY runs `Arm A` (`ICE-blind`, cap=15 -> `+0.004`), leaving **~80%+ of `test.parquet` (`ICE-covered`)**, **all Cross-Formula (`CF`) Rank-1 errors**, and **all `[0.83, 0.88)` False-Library-Guard (`FLG`) hits** completely locked!
- **P0 `0.531`-Faithful Zero-Leak Ruler (`experiments/s37_p0_ruler/`, `N = 1,485` mols, `32,644` rows)**:
  - 100% 0%-leak across all 9 models (`FPNet_fold0`, `ICEBERG 2.1`, `GLACIER`, `V10_CV`, `V9_CV`, `V7CP_CV`, `V11_CV`, `V12-XL Stage-1`, `V14-Depth3 Stage-1`). Realistic 3-class split (`class1=675`, `class2=571`, `class3=239` strictly `0/239` absent).
  - Fidelity Gates PASSED: `C2 Arm A` = `+0.00441` (`w35`) / `+0.00513` (`w30`) matching live `+0.004`; `S35a` = `-0.00038` matching live flat `0.531` tie!
  - Solo MRR (`1,196` hits): **`#1 V14-Depth3 (0.76706)`**, `#2 V12-XL (0.76482)`, `#3 V10_CV (0.75335)`, `#4 GLACIER (0.75295)`, `#5 ICEBERG (0.75006)`.
- **Campaigns & Shortcuts Cleanly KILLED**:
  - `J2P_FULL` (learned ML adjudicator): caught `in_train` shortcut (`c_in_train=+1.29`); permanently BANNED `in_train`, `pop_prior`, `v66_score`.
  - `C3` Phase-0 Pilot (`S37RegioSlateHead`, 2.32M params on frozen `V12+V14` peak alignments): failed Phase-0 Kill Gate (`-0.00752` below `Avg(V12+V14)` on unseen `P0` when trained cleanly due to Stage-1 Level-1 memorization gap `0.952` vs `0.753`); **KILLED cleanly**.
- **Winning Pure-Physics Candidate `S37a = S5_LOCKED` (0 ML params, 6 separate neural votes `V10,V9,CP,V11,V12,V14` + `ICE` + `GL`)**:
  - Exact 4 branches (priority `CF -> FLG -> ArmA -> ArmB`, max 1 Rank-1 swap/mol, strict `metric_key` dedup, fail-closed on unscored/VT leads & unknown adducts):
    1. `CF` (`lib < 0.825`, `is_cov`, diff-formula, `ppm <= 5.0`, `fu >= 1.5, ag >= 0.15, cap=20`) -> P0: `33 (19W/0L = 100%)`!
    2. `FLG` (`0.83 <= lib < 0.88`, non-weak, **ALL 8M `has_i and has_g`**, same-f or `ppm <= 5.0`, `fu >= 1.4, ag >= 0.25, cap=10`) -> P0: `5 (5W/0L = 100%, 0/58 Class-1 losses!)`!
    3. `ArmA` (`lib < 0.825`, ICE-blind, 6P unanimous, same-formula, `cap=15`) -> P0: `50 (17W/11L)`, `np246 STRICT202`: `9 (2W/0L)`!
    4. `ArmB` (`lib < 0.825`, `is_cov`, 6P+IG unanimous, same-formula, `fu >= 1.5, ag >= 0.20, cap=25`) -> P0: `50 (26W/5L, 0/233 weak R1 truths broken!)`!
  - **Multi-Ruler Audited Lift (vs exact `sanpier 0.531`)**:
    - `P0 STD (30/50/20)`: **`+0.02494`** (`[+0.01820, +0.03225]`, `p=1.0000`) | `Class 1` (`w_Class2=0` bound): **`+0.00560`** | `Class 2`: `+0.04635`.
    - `P0 WEAK_ABSENT` (worst-case, all weak R2–25 erased, all 233 weak R1 preserved): **`+0.00709`** (`p=1.0000`, `0/233` weak R1 truths broken!).
    - `P0 ULTRA_STRONG` (`v66 + 0.35*(ICE+GL)` upstream): **`+0.01197`** (`p=1.0000`).
    - `P0 SHUFFLE_NULL`: **`-0.00745`** (`ArmB/CF/FLG` fire `0–2` times across 3 seeds!).
    - `np246 STRICT_0LEAK_202`: **`+0.01036`** (`[+0.00337, +0.02054]`, `p=1.0000`, `SHUF=-0.00160`, `0` false CF/FLG).
    - `CV5.0 (5 Murcko folds)`: `V14+V12 vs V12` = `+0.00679` (`5/5` folds positive, `p=0.9865`).
  - **`cdx(max)` Binding Verdict (`experiments/s37_c1_adjudicator/cdx_s37_signoff_reply.md`)**: **CONDITIONAL-GO** for single-slot commit **`S37a = S5_LOCKED`** (`FLG [0.83, 0.88)`, 6 separate neural votes); hold `S6` in reserve pending `S37a` LB readback (`realistic LB expectation: 0.535–0.545`).
- **Stage-2 Full-Train `V14-Depth3-28ch-XL` (`s42`) Trained & Bridged**:
  - Trained on 100% `train.parquet` (`274,195` mols, `24,824` iso groups, `36,000` steps, `140.3 min`, `c75=0.7002, ent=0.7121, iso_t1=0.711`, `0` NaNs, `sha=9c6bd187d276...`).
  - Unseen `test.parquet` (`400` mols) Bridge vs audited `Stage-1 V14`: `median Spearman = 0.8862`, `mean = 0.0300 (sd=0.0438)` vs `0.0302 (sd=0.0448)`.
- **Local Staging & All 5 E2E Verification Suites PASSED (READY FOR USER COMMIT APPROVAL — ZERO KAGGLE PUSH DONE)**:
  - Dataset: `datasets/casmi26-s37-v12v14-bundle/` (`189.6 MB`, 3 SHA-256 pinned checkpoints + 10 verified `src/` modules).
  - Notebook: `notebooks/submission/casmi26-s37a-pure-sanpier-c1/casmi26-s37a-pure-sanpier-c1.ipynb` (`43` cells, `908.1 KB < 950 KB`, Cells `0–36, 38–40, 42` 100% SHA-identical to `sanpier 0.531`).
  - Scale & Timing (`400×25` real `test.parquet`): `189.7s` on RTX 4080 (`407.5 MB` peak VRAM, `2.17 GB` RSS) -> `~11.1 min` added on Kaggle 2×T4 -> **`~7h 45m` total (`> 70 min` margin below 9h timeout)**.
  - Remaining daily Kaggle quota: **`5/5` intact** (`S37a` awaits user approval before dataset upload + kernel push!).
