# CASMI26 — 7-Day Gold-Medal Improvement Plan v3 (0.531 → 0.545+)

**Hostile Chief-Scientist verdict first:** the two prior model bets are dead (S26 frozen-residual: HARD KILL; S22-XPhys-NP/IsoSet: genuine OOD kills), and every post-processing-only lever has a measured ceiling of **≈0.532–0.533**. The S27 floor we just staged is the correct base, but **Gold (≥0.545) is an upper-tail outcome, not the modal forecast**. The only route with measured headroom is a *recall-first Top-100/source-union* plus a *candidate-set-aware, spectrum-conditioned listwise reranker* — our third and final modeling shot. If it repeats S26's centrality shortcut or S22's synthetic→real OOD failure, Gold is out of reach and the honest play becomes 0.534–0.539 with a conservative private hedge.

Read-only contract honored: no workspace file was created/edited/deleted other than this document; no Kaggle push/submit; `experiments/cv42_ruler/` untouched; all checks via `.mamba-repro312/bin/python -B`, each <60s.

---

## 0. Competition card (fact base)

- **Task:** given multi-spectrum MS/MS evidence per molecule (positive/negative, multi-CE, multi-adduct), submit a ranked list of ≤25 SMILES per molecule; scored by mean reciprocal rank at cutoff 25 (**MRR@25** = mean over 400 hidden molecules of 1/rank, 0 if absent; one rank-1-equivalent unit ≈ +0.0025 LB over 400, ≈ +0.0073 over the 124-molecule public split).
- **Splits:** Public ≈ 124 / Private ≈ 276 (workspace estimate). **Public is a 124-sample noise channel**; a single rank-1 flip moves it by ~0.007–0.008.
- **Constraints:** Kaggle notebook ≤ 8.5h on Nvidia T4 (our S27 runs near that ceiling: `C2_START_MAX_H=8.80`); **strict Zero-NIST**; no test-set probing beyond the visible 400.
- **Local resources (verified on disk):** RTX 4080 32GB; 65GB free; `input/train.parquet` = **2,539,608 spectra** (enveda-180 1,153,785; pluskal_ms2 527,581; riken 347,171; gnps 220,849; massbank 101,727; mona 92,416; spectraverse 50,933; msdial 40,765; drug_plus 2,545; enveda-np-examples 1,184; masaryk 652 — **no NIST entries**); pool = **710,701 molecules** (`casmi26-v2-pool/pool_meta.parquet`, 9 cols).
- **Leaderboard 2026-12-07:** #1 0.575, #3 0.561, #10 0.552, #20 0.544; Gold cutoff ≈ #24 ≈ 0.542–0.544.
- **Baseline:** sanpier 0.531 notebook = jnliang e160 V66AG pipeline + STRAT + **Cell-41 Neural Rank-1 Swap (C2 arm a)**; S27 = 0.531 + Wave-10 D2/DNX (Cell 7) + LinearRank_PinR1 (Cell 37), expected floor 0.532–0.535.

**Frozen CV4.2 anchors (certified dual-pass ruler, all recomputed independently):**

| Layer | Value |
|---|---|
| cb / hard / np1500 exact live 6P KEEP1 | 0.93169 / 0.77617 / 0.87313 |
| NP246 exact live KEEP1 6P (R@25) | 0.42716 (197/246) |
| NP246 best D2+0.5DNX F7a candidate-set | 0.43927 (R@25 214/246); KEEP1=False 0.45196 |
| sealed20 Prod+1.0D2 / Fusion z(Prod+1D2)+0.5z(DNX) | 0.75330 / 0.76659 (Δ +0.01329, CI [+0.00022,+0.02689]) |
| V66AG C1 / C2 / C3a (premerge → 5-slot → guarded-promotion) | 0.97960 / 0.98824 / 0.36053 → 0.51912 → 0.68079 (early-S5 0.71849) |
| PubChem-alone control (dev upper bound) | 0.95133 (R@25 244/250) |

**Pre-registered Gold gate (from `cv42_eval_ruler.py`, binding for any new admission/reranker):** full-pipeline weighted MRR@25 gain **≥ +0.005**; Class-1 zero rank-1 changes and Δ ≥ −0.001; Class-2 ≤1 displaced truth and Δ ≥ −0.0005; Class-3a ≥5 net new R@25 truths with paired-clustered CI lower > 0 and better than shuffled control; G1/G6 determinism gates pass.

---

## 1. Brutal diagnostic & score-gap accounting

### 1.1 The 400-molecule ledger

MRR@25 = Σ 1/rank over 400. One "unit" = a truth moved from rank k to rank 1 adds (1 − 1/k); from absent to rank 1 adds 1.0. +0.014 (Gold over S27) ≈ **5.6 units**; +0.044 (0.531 → 0.575 #1) ≈ **17.6 units**. A rank-2→1 flip is worth 0.5 units (≈+0.00125 LB).

### 1.2 Exact four-bucket telescoping decomposition (measured, `item2_error_budget`)

| Panel (n) | Live MRR | Bucket A recall miss | Bucket C R1-wrong same-formula | Bucket D cross-formula R1 | Bucket E same-formula R2–25 |
|---|---:|---:|---:|---:|---:|
| cb (120) | 0.93169 | 0.00833 (12.2%) | **0.04583 (67%)** | 0.00000 | 0.01414 (21%) |
| hard (500) | 0.77617 | 0.00000 | **0.18300 (82%)** | 0.00200 | 0.03883 (17%) |
| np1500 (1500) | 0.87313 | 0.00000 | **0.09369 (74%)** | 0.00620 | 0.02698 (21%) |
| NP246 (246) | 0.42716 | **0.19919 (35%)** | 0.26016 (45%) | 0.01070 | 0.10279 (18%) |

Two structurally different regimes:

- **NP246 (library-absent/Class-3-like):** the binding constraint is **admission (Bucket A, 34.8% of loss)**. 230 truths reachable, only 197 in FPNet Top-25; 16 dropped beyond Top-100 (median PubChem window 9,428 candidates); 33 sit in ranks 26–100. D2 puts 17/33 into Top-25, DNX 20/33, **FPNet+0.25·pop 30/33**. The correct-join D2/DNX tail injection lifts the simulated Class-3 V66AG cohort 0.36053 → 0.39015 with R@25 99→197 (**98W/0L**). This is the largest *verified* lever in the repo.
- **cb/hard/np1500 (library-present):** the binding constraint is **Bucket C — the KEEP1 lock keeps the wrong rank-1** (67–82% of loss). On np1500, strata where all six scorers disagree with the incumbent rank-1 (n=166) show Δ **+0.04028 (12W/2L)** if unlocked; ≥0.75-disagree (n=288) +0.01896; but the same unlock is **−0.02407 on cb's unanimous strata (n=9)** and −0.00494 at lib_max≥0.85. KEEP1 is therefore *risk control*, not a free loss — it must be unlocked **conditionally and per-regime**, never globally.

### 1.3 Where +0.014 (Gold) and +0.044 (#1) actually live

| # | Source | Measured local evidence | Realistic hidden-test contribution (400-mol scale) | Verdict |
|---|---|---|---|---|
| 1 | **Admission / Recall@25** (Class-3a + Class-2 tail) | NP246: 33 truths in ranks 26–100 recoverable (FPNet+0.25pop → 30); C3a 99→197 R@25 (98W/0L) | **+0.005–0.010** (2–4 units) if private has ≥15–20% Class-3a | **Do first; cheapest.** |
| 2 | **ICE-blind Rank-1 forward-sim unlock** (C2a) | tof2k: capped +0.01812 (71W/1L); np1500: +0.00662 (24W/15L); cb arm-b: −0.01667 (0W/4L) | **+0.002–0.006** if private ICE-blind share ≈ visible's 6.8–28% | Extend only arm-a; arm-b dead |
| 3 | **Conditional KEEP1 uncaging** (6P disagreement + new scorer) | np1500 unanimous-disagree +0.04028; NP246 KEEP1=False +0.01065→+0.01454; cb −0.00184..−0.02407 | +0.001–0.004 conditional | Only with Bet-A reranker as referee |
| 4 | **Ranks 2–25 de-walling** | LinearRank_PinR1 hard+np1500 combined +0.00218 CI [+0.00094,+0.00340] (76W/34L); tof2k +0.00290; cb −0.00052 (gated) | **+0.0005–0.0015** (already in S27) | Done (S27) |
| 5 | **Candidate-set-aware reranker residual** (the 48–72h bet) | NP246 F7a best 0.43927 (+0.01212 over 6P); KEEP1=False F7a 0.45196 | **+0.002–0.006** if it survives real-timsTOF gates (S26/S22 both failed here) | The Gold hinge |
| 6 | **External spectral library / bigger catalogue** (what #1/leaders likely have) | Not measurable on our disk; 41.8GB public fingerprint bundle audited as unusable without index engineering; Zero-NIST blocks NIST14/20 | +0.006–0.010 for them, **0 for us in 7 days** | This is most of the 0.044 gap we cannot close |

**Net honest accounting:** levers 1+2+5 overlap on the same queries (20–30% discount). Central: S27 floor +0.004–0.009 → **0.536–0.542**. Gold 0.545+ needs the reranker to be real and the private Class-3a share to be at the high end: **upper tail only**. #1's 0.575 additionally implies discrete external sources we don't have; chasing it is negative-EV.

### 1.4 Pipeline/backbone autopsy (what is already proven dead vs alive)

- **spectrum-model-long** (ahmedberatozer): standalone timsTOF MRR 0.85705 (646 mols); s18a (0.65 long + 0.35 v80) 0.86015; superseded by **S19-H1P 0.93267** (Δ +0.07252 vs s18a, 101W/10L). Long-alone has no production niche; H1P physics is the value and it is not currently in the V66AG 6P.
- **S22-XPhys-NP-384 (Fwd + IsoSet): GENUINE KILL** (4-hard-signals audit, reproduced). Standalone: cb 0.78997/0.60908/0.60458 vs parent 0.93341; hard 0.78297/0.57857/0.57456; enp231 0.34266/0.20425/0.20180. S22-only KEEP1 fusion ≤ parent everywhere (cb 0.93157 vs 0.93169; hard 0.77479 vs 0.77617). Cause: **synthetic-enveda-180-dominated training → real-timsTOF OOD**, val 0.8236 did not transfer. Do not reuse its checkpoint; do reuse its *leak-free split discipline*.
- **S26 frozen-residual slate-diff: HARD KILL** (item4). Hard-panel truth-centroid artifact (TanCentroid MRR 0.685/0.536 on hard; spectrum-free TanOnly +0.00686 fused, 4/5 folds) — **any relational model must now beat a Tanimoto-centrality control on top of a shuffled-spectrum null**. No model decision may be made on hard alone ever again.
- **DreaMS family:** D2 = strong retrieval backbone (NP246 standalone 0.45347, R@25 205; cb 0.74244); DNX = weak alone (0.39184 NP246; cb 0.76873) but complementary: Dev80 D2+0.5DNX **+0.01823 CI [+0.01091,+0.02562]**; sealed20 **+0.01417 CI [+0.00034,+0.02829]**; enp231 Top-100 +0.01758 (CI crosses 0), R@25 193→199. DreamsNP is the most orthogonal family on cb (ρ≈0.39 vs 2x384/V10/ICE) — the best "independent 5th family" candidate, not Fwd384 (ρ 0.93–0.95 vs V10/V9 on cb).
- **FPNet:** the incumbent candidate-source ranker; NP246 base 0.41287. Its Top-25 selection is the recall bottleneck, not its scoring.
- **ICEBERG/GLACIER:** positive-mode only (`[M+H]+/[M+Na]+`; GL adds NH4/H2O-loss proxies). **Negative/all-adduct blind spot** is real but bounded: visible test neg-only 27/400 (6.8%), exact 4P fallback 27 (6.8%); tof2k neg-only 500 (25%), 4P fallback 563 (28.2%); np1500 172 (11.5%)/209 (13.9%); cb 7/120 (5.8%)/10 (8.3%). V11 already cross-polarity; a new negative forward simulator caps at +0.001–0.004, not a Gold lever alone.
- **FIORA-v2:** vs FRNet on hard fold0 +0.03886 CI [−0.00597,+0.08293], p>0=0.958, n=100 — suggestive for hard isomers, not decision-grade, and FRNet is not our incumbent.
- **Spectral-library retrieval path:** 1 match miss on cb (R@25 119/120); sealed20 22 window misses = 9 large adduct/mass errors, 5 `13C`+1Da isotope, 4 ppm50–500, 4 ppm10–20 — mostly **external-library metadata corruption** (visible-test trigger probability 0/400 for ClusterNM fixes, item3). The `13C+H2O` tail rescue is verified on sealed20: +0.00575 CI [+0.00017,+0.01555], grp_net +0.00414 (6 rescued, 0W/2L dilution) — a cheap safe tail fix, not a headline.

---

## 2. Exact audit of sanpier 0.531 C2 & Rank-1 unlocking

### 2.1 What Cell 41 actually does (code-verified)

Arm a (ICE-blind lists): among the final Top-25 after STRAT, find same-formula candidates that **all four neural families (V10, V9, CP, V11) score above the leader** (z-scored over the list); pick the max agreed margin; swap challenger→rank1, leader→rank2. `C2_ARM='a'`, `C2_CAP=15` molecules (margin-sorted), `C2_LIB_GUARD=0.825` (library-matched lists skipped), hard time guards 8.80/8.90h, **fail-closed** (any error ⇒ byte-identical 0.531 output). Arm b: same agreement rule on ICE-covered lists ranked by the e160 fused margin with ICE/GL weights, `fused>0`. Arm c: layer-20 audit only.

### 2.2 CB Arm-b vs ICE-blind Arm-a — verified and explained

The 6-second CB check is reproduced in math and consistent with the audits:

| Setting | Eligible | Result | Δ MRR@25 |
|---|---|---:|---:|
| CB n=120, full V66AG **with ICE+GL**, arm b | 4 | **0W/4L** | **−0.01667** (all 4 truths demoted R1→R2) |
| CB, 6/6 agreement (ICE+GL+4 neural) | 3 | 0W/3L | −0.01250 |
| tof2k n=2000 ICE-blind, arm a, cap 3.75% (75) | 373 | **71W/1L** | **+0.01812** |
| tof2k, arm a, ALL eligible | 373 | 259W/46L | +0.06530 (oracle-ish) |
| np1500 ICE-blind, arm a, cap 3.75% (56) | 115 | 24W/15L | +0.00662 |
| np1500, arm a, ALL eligible | 115 | 50W/39L | +0.01434 |

**Mechanism (first principles):** on an ICE-covered list, V66AG's rank-1 was *already chosen by fused forward-simulation evidence* (ICE+GL + Engine-2 RRF; Arm-1D showed 4/4 wrong PubChem promotions repaired and 0 truths broken). A 4-family agreement among V10/V9/CP/V11 — correlated neural families — is then either redundant or systematically wrong, and the swap demotes a truth that forward-simulation had correctly placed. On an ICE-blind list, the incumbent rank-1 was chosen with **no forward MS/MS checking at all**; a unanimous four-family margin is genuinely new evidence, hence 85–95% precision on tof2k. The precision is regime-dependent: 85% on tof2k, 56% on np1500, 0% on cb-arm-b. **This is the single most decision-relevant fact in the notebook.**

### 2.3 What can safely extend C2a — and what cannot

1. **Cap/margin extension (arm-a only):** raise `C2_CAP` 15→30 with a **minimum agreed-margin floor** (calibrate the floor on the ICE-blind panels only, never cb). The tof2k margin-sorted tail stays high-precision for a while. Expected +0.002–0.005 public, ±0.003 private. Kill: capped W/L < 2:1 on an ICE-blind panel mixture ⇒ freeze at cap 15.
2. **A 5th independent family:** must be *orthogonal on the ICE-blind panels*, not just "a neural model". Fwd384 is **not** independent (ρ 0.93–0.95 vs V10/V9 on cb); **DreamsNP** (ρ≈0.39 vs everything) is the leading candidate. Rule: 5/5 agreement required, margin floor raised, and only arm-a. Expected +0.001–0.003 if DreamsNP adds signal on tof2k.
3. **Arm b on ICE-covered lists: DEAD.** 0W/4L. No margin/threshold rescues a mechanism whose premise (no forward checking) is false there.
4. **Negative-mode ICEBERG/GLACIER blind spot:** the fix is a *new negative forward scorer*, not more agreement among the four existing families (they already fire on those lists). This is Bet B, expected +0.001–0.004, bounded by the 6.8–28% ICE-blind share.
5. **`lib_max` guard:** keep 0.825; do not lower it to fire more lists — cb's hi-lib stratum is exactly where de-walling (LogRank −0.00494) and R1 movement (−0.00494) both lose.

### 2.4 The two audited S27 upgrades (what they are and what they're worth)

- **Wave-10 D2+DNX on the Class-3 PubChem channel** (Cell 7): `pc_runner` computes `z_pc = scale·(z_prod + 0.50·z_d2)`, Top-100 union cached; Frozen Cell 40 runs 2-seed DreamsNX with `alpha=0.35`, `keep_rel150_r1=True`, `lib_tau=0.90` on rerun. Verified effects: sealed20 Fusion +0.01329; Dev80 +0.01823; enp231 +0.01758; C3a R@25 99→197. Public LB expectation for this graft: +0.003–0.006 (Class-3a share ≈ 20% × 0.03 MRR × transfer 20–35%).
- **LinearRank_PinR1** (Cell 37 Step 6, `lib_max<0.825`): replaces `1/(i+2)` base with `[len−i]` linear base on the R2–25 fusion, rank-1 pinned, selftest asserted. Measured: tof2k **+0.00290** (scaf +0.00312); hard +0.00357; np1500 +0.00103; cb −0.00052 (flat, gated). Combined leak-free (hard+np1500) +0.00218 CI [+0.00094,+0.00340] (76W/34L).
- **S27 central expectation: 0.532–0.535.** Do not re-audit these two; they are the floor. All further work stacks on top or ships beside them.

---

## 3. Ranked hypothesis portfolio (strict score-climb cards)

Evidence grades: **[R]** = certified CV4.2 ruler (dual-pass, manifest-hashed); **[A]** = item2/item3/item4/4HS independent audits; **[U]** = user/terminal check (cross-confirmed where possible). Kill gates pre-registered per `cv42_eval_ruler.py`.

| # | Hypothesis | Mechanism | Evidence / analogy | Falsification experiment (leak-free CV4.2: tof2k + np1500 + NP250 + sealed20 + cb; **zero hard-only decisions**) | Expected LB gain (pess/central/opt) | Cost (GPU-h / T4-h) | Risk | Hard-kill gate |
|---|---|---|---|---|---|---|---|---|
| **H1** | **Admission fix:** FPNet+0.25·pop Top-25 promotion + D2/DNX source-union over the full PubChem Top-100, before ranking | Recall ceiling is the binding constraint on Class-3a (34.8% of NP246 loss). Population prior is a *source-calibration* term, not a spectral claim. Analog: LLM-Science-Exam — retrieval ceiling dominated final score (RAG-side recall, not reranking, decided the podium) | [R] 30/33 truths ranks 26–100 enter Top-25; C3a R@25 99→197 (98W/0L); D2/DNX union R@25 211/246 | Rebuild Top-100 with `chem.score_key` joins (identity-corrected); measure R@25 / R@100 on NP246 **before any training**; then end-to-end C3a on the 250-mol V66AG cohort | +0.002 / **+0.004** / +0.007 | 2–4 GPU-h / +0.3–0.8 T4-h | Low. Class-2 has 1 known truth-loss case (FBWWXAGANVJTLU rank 23); popularity prior can demote exact library hits | Advance only if R@100−R@25 ≥ 5pp and end-to-end C3a Δ ≥ +0.005 with C1/C2 gates green |
| **H2** | **C2a extension:** cap 15→30 + margin floor on **ICE-blind lists only**; optionally add DreamsNP as a 5/5-agreement family | ICE-blind incumbents had no forward-sim; 4-family agreement is new evidence there (85% precision tof2k). On ICE-covered lists it is redundant/wrong (0W/4L) | [R/A/U] tof2k 71W/1L capped; np1500 24W/15L; cb arm-b 0W/4L −0.01667 | Same-fold, same-seed A/B on ICE-blind panel mixture: margin-floor sweep, cap sweep; report W/L and scaffold-clustered CI | +0.001 / **+0.003** / +0.006 | 0 GPU-h / +0.0 T4-h (pure postproc) | Medium: private precision <60% ⇒ −0.002..−0.004; 124-mol public is one or two bad flips away from −0.008 | Capped W/L < 2:1 ⇒ freeze cap=15, no 5th family |
| **H3** | **Candidate-set listwise meta-reranker** (Bet A below): per-candidate embeddings = score traces (V10/V9/CP/V11/ICE/GL/D2/DNX + lib_max + formula/mass + FRNet frag-explanation features) + pairwise Tanimoto/peak-share context, 2-layer slate transformer, ListNet loss over same-formula groups, isotonic margin → protected-R1 swap | Item3: missing architecture is candidate-to-candidate competition; item4: protected-R1 listwise rerank over existing traces is the only credible Gold route. Top-K metric structure: rank/calibration-invariant fusion can add free wins only if a new conditional signal exists | [R] NP246 F7a 0.43927 (+0.01212); KEEP1=False 0.45196; np1500 unanimous-disagree strata +0.04028; analogy wikipedia-image-caption (listwise NDCG@K: set-context beats pointwise) | Train on S26's clean real-spectrum slate split (8,902/1,776 slates, 5 identity/scaffold-disjoint folds); **must beat (i) shuffled-spectrum null and (ii) Tanimoto-centrality control** (S26 trap); eval end-to-end on tof2k/np1500/NP246 | +0.000 / **+0.004** / +0.008 | 6–9 GPU-h / +0.5–1.0 T4-h | High: two prior candidate-set models died (S26 centrality, S22 OOD); residual may correlate >0.98 with 6P | ≥+0.005 end-to-end on tof2k OR np1500 (CI lower >0), no panel <−0.002, ρ(resid,6P)<0.98, beats both controls — else **Gold: abandon** |
| **H4** | **All-adduct negative-mode forward specialist** (extend FIORA-v2 or fine-tune an ICE/GL-style head on the 639,968 negative spectra on disk; target `[M-H]−/[M+FA-H]−/[M+Cl]−/2M−` + multi-CE) | ICE/GL are positive-only; 6.8% (visible) to 28.2% (tof2k) of molecules fall to 4P and get no forward check at rank-1 — exactly the C2a regime | [R/A] tof2k 563/2000 exact-4P; FIORA-v2 vs FRNet +0.03886 on hard n=100 (p>0 0.958); item3 ceiling +0.001–0.004 | Fine-tune on negative spectra with adduct FiLM; eval standalone + fused on the ICE-blind subset of tof2k/np1500; scaffold-clustered CI | +0.000 / **+0.0015** / +0.004 | 4–6 GPU-h / +0.4–0.8 T4-h | Medium: V11 already cross-polarity; negative data are noisier (adduct mislabeling 45/377 on sealed20) | No ≥+0.003 on ICE-blind tof2k subset (CI lower >0) ⇒ kill |
| **H5** | **Class-3a PubChem promotion repairs:** lower the <150Da admission cutoff, fix `lib_max≥0.9` PC bypass, extend 5-slot budget when PC#1 is generated & Engine-2 agrees | 9 C3a misses decompose exactly: 4 lib≥0.9 bypass, 3 <150Da cutoff, 2 outside 5-slot budget. Engine-2 repaired 4/4 wrong promotions, broke 0 truths (Arm-1D) | [R/A] item2 autopsy of all 9 misses; Arm-1D 4/4 repaired | Replay the 250-mol V66AG cohort with each repair separately; require zero C1/C2 change and Engine-2 RRF survival | +0.0002 / **+0.0008** / +0.002 | 0 GPU-h / +0.0 T4-h | Low–medium: `pc_margin` separation is population-bias, NOT MS2 signal (z_margin identical across classes) — do not use it as a promotion score | Any C1/C2 regression or a PC-promoted truth surviving Engine-2 wrongly ⇒ revert |
| **H6** | **sealed20 tail rescue:** `13C`+1Da and H2O-loss window tail only on external-library (np/nplib) queries, ranks 21–25, no rank-1 movement | 5/22 window misses are `13C`+1Da isotope errors; 4 are ppm50–500. Tail-only avoids decoy inflation (median cands 53→80→149 at 20ppm+13C+H2O) | [R] Tail21_25_20ppm_13C_H2O +0.00575 CI [+0.00017,+0.01555], grp_net +0.00414 (6 rescued / 0W/2L) | Same-group paired bootstrap on sealed20; then replay on cb/hard to confirm zero C1/C2 movement | +0.000 / **+0.0008** / +0.002 | 0 GPU-h / +0.1 T4-h | Low. Visible-test transfer probability of mass-window fixes is literally 0/400 (item3) — value only if private carries external-lib metadata errors | Any dilution loss on cb/hard ⇒ kill |
| **H7** | **External spectral-library expansion** (host-approved, Zero-NIST: latest MassBank/MoNA/GNPS2/MSnLib/Enveda-180 public releases, dedup vs train) | Two independent teams at 0.575 imply a discrete extra candidate/library source; our catalogue/pool alone caps us below that | [A] roadmap H5 central +0.006 (0.003–0.010); 41.8GB public fingerprint bundle audited unusable without index engineering | Ingest one library, normalize adducts/keys, measure new *key* coverage of NP250/sealed20 truths without spectra; then add as Class-1 candidates | 0 / +0.002 / +0.006 | 6–10 GPU-h (embedding cache) / +0.2–0.5 T4-h | Medium: Zero-NIST compliance, provenance, adduct normalization bugs; class-1 library overlap is exactly the kind of public gain that can regress on a Class-2/3-enriched private split | No ≥+0.003 on a truth-blind coverage check ⇒ stop after one library |

**Execution order by expected gain/hour:** H1 → H2 → H5+H6 (parallel, zero-GPU) → H3 (the hinge) → H4 (parallel, lower EV) → H7 (background, only if host-allowed assets are already at hand).

---

## 4. Deep technical blueprint — top 2 high-ceiling bets

### Bet A — Recall-first Top-100/source-union + candidate-set listwise reranker ("CV4.3")

**Goal:** convert the measured NP246 headroom (F7a 0.43927, KEEP1=False 0.45196) into a *live-pipeline* gain without repeating S26 (centrality shortcut) or S22 (synthetic→real OOD).

**Stage A1 — admission (cheap, deterministic, no training):**
- Rebuild the PubChem Top-100 with identity-corrected `chem.score_key` joins (the known mixed-key defect caused the Top-100 omissions).
- Candidate set = union of FPNet-Top100, D2-Top100, DNX-Top100, PubChem Top-100, pool window ±10ppm (measured query mass), each candidate scored by `z(prod)+0.50·z(d2)` and `z(prod)+0.50·z(dnx)`; promote FPNet ranks with `+0.25·pop` prior (verified 30/33 recovery).
- Guards: `lib_max≥0.9` bypass removal, <150Da window repair, Engine-2 RRF protection (Arm-1D protocol), KEEP1 on Class-1/2 library-matched lists.

**Stage A2 — the reranker (the new model):**
- **Inputs per candidate:** (i) frozen score traces — V10, V9, CP, V11, ICE, GL, D2, DNX, Fwd384, FPNet, library_max, source flags; (ii) physics features — formula, exact mass, `cand_abs_ppm_cal`, adduct-compat flags; (iii) FRNet fragment-explanation features (`frag_share_le1/le2`, unexplained top-10 peaks, neg-mode flag). **Candidate-set context:** pairwise Tanimoto (whitened), shared-peak coverage, source-disagreement count. No raw graph/molecule embeddings — those are S22's OOD-prone path.
- **Architecture:** per-candidate MLP (d=256, dropout 0.1) → 2-layer candidate self-attention (4 heads) with query multi-spectrum summary token (mean/max-pool of the V66AG spectra cache, float64 mass-defect features optional) → logits; **ListNet listwise softmax** over same-formula isomer groups; isotonic-calibrated swap margin on OOF.
- **Data:** S26 clean slate split (8,902 train / 1,776 dev slates; 0 panel-key overlap; 5 identity/scaffold-disjoint folds) — *real-spectrum slates only*, **no synthetic enveda-180 slates, no hard-panel-balanced slates** (the two proven death modes). Augment with the real V66AG cohort-B/C3a lists (labels known from construction, excluded from folds by scaffold).
- **Fold split:** same 5 identity/scaffold-disjoint folds as S26; early stopping on dev MRR@25 with `ddof=1` gl_fuse parity.
- **Wall-clock:** feature/cache build 1–2h + 5 folds × ~45–70min ≈ **6–8h total on RTX 4080** (model ~5–10M params, slate batch 16–32). **T4 inference:** traces already cached in the notebook; forward pass over 400×≤100 candidates <15min; total added runtime budget **<1h**, keeping the notebook under 8.5h.
- **Why it avoids S26:** trained on uniform real slates, spectrum-conditioned, and must **beat the Tanimoto-centrality control** (which killed S26) and the **shuffled-spectrum null**. **Why it avoids S22:** no synthetic-domain training, no raw-graph embedding, gated on real timsTOF panels.
- **Kill gates (pre-registered):** end-to-end ≥+0.005 on tof2k OR np1500 (paired, scaffold-clustered CI lower >0); every panel ≥−0.002; residual-vs-6P Spearman <0.98; beats both controls; C1/C2/C3a class gates per §0. Any miss ⇒ abandon Gold framing, ship only H1/H2 floor.

### Bet B — All-adduct negative-mode forward specialist

- **Route 1 (preferred, existing asset):** FIORA-v2 stage2 checkpoint → fine-tune 1 epoch on the 639,968 negative spectra (pluskal/gnps/massbank/riken/mona negative subsets) with adduct FiLM (`[M-H]−`, `[M+FA-H]−`, `[M+Cl]−`, `2M−`) and timsTOF GRL to prevent instrument shortcut. ~2–3h on 4080.
- **Route 2 (fallback):** extend the ICEBERG head's adduct set to negative adducts using the same forward-simulation loss, initialized from the ICE checkpoint, 3–4h.
- **Evaluation:** standalone MRR on the ICE-blind subsets (tof2k 563, np1500 209, cb 10, hard 63) + fused as a 5th/7th family with KEEP1; then feed it into H2's 5-family agreement. **Inference:** +0.4–0.8 T4-h.
- **Kill:** no ≥+0.003 on the ICE-blind tof2k subset (CI lower >0), or any ICE-covered regression ⇒ kill; C2a stays 4-family.

**GPU budget:** Bet A ≈ 8h + Bet B ≈ 5h + H1 caches ≈ 4h ≈ **17 GPU-h of 140 available**; T4 additions ≈ +1.5–2.0h on top of S27's ~8.6h ⇒ must reclaim time by caching (D2/DNX/FPNet traces precomputed in input datasets) — **the T4 8.5h ceiling, not GPU, is the real scheduler.**

---

## 5. Day-by-day execution schedule (Dec 8 → Dec 14) + 14-slot submission budget

**Tracks:** [F] Floor/staging, [A] Bet-A admission+reranker, [B] negative specialist, [H] hedging, [Fz] freeze. Milestones are gates, not calendar decorations.

| Day | [F] Floor / cheap | [A] Reranker | [B] Negative | Submissions (slots) |
|---|---|---|---|---|
| **Dec 8** | Submit **S27 floor** (slot 1) → expect 0.532–0.535. Stage H5+H6 patches (slots 2–3 dry-run) | Build identity-corrected Top-100 union; measure R@100−R@25 (H1 gate) | — | 1–3 |
| **Dec 9** | Submit **S28 = H1 admission** (slot 4) | If H1 gate green: build score-trace cache; start 5-fold training | Start FIORA-v2 negative fine-tune (parallel) | 4 |
| **Dec 10** | Submit **S29 = H2 C2a-ext** (slot 5); **S30 = H5+H6** (slot 6) | Train folds 3–5; OOF isotonic calibration | B standalone eval on ICE-blind panels | 5–6 |
| **Dec 11** | — | **Bet-A kill-gate day:** tof2k/np1500/NP246 end-to-end. GREEN ⇒ stage reranker; RED ⇒ Gold downgraded, pivot to floor-polish | B fused eval; H2 5-family test | — |
| **Dec 12** | — | GREEN: submit **S31 = reranker v1** (slot 7); build v2 (margin/weight sweep, 1 variable at a time) | B into pipeline if its gate passed (slot 8 optional) | 7–8 |
| **Dec 13** | Conservative hedge candidate freeze (S27+S28+S29 max-safe) | Submit **S32 = reranker v2** (slot 9). **No new methods after this day** | — | 9–10 |
| **Dec 14** | **Final 2-submission protocol** (slots 13–14): CV-best aggressive vs conservative hedge; `submission_guard.py` + endgame checklist; freeze with written rationale | | | 11–14 |

**14-slot ledger:** 1 floor + 2 cheap (H5/H6) + 1 H1 + 1 H2 + 1–2 reranker + 1 negative + 1–2 hedges = 8–10; **reserve 4** for the final protocol and one emergency rollback. Rule: never spend a slot on a seed rerun; every slot has a pre-written hypothesis and expected sign.

**Final 2-submission selection protocol:**
- Score all candidates on the **private-weighted, class-mixed benchmark** (estimated 25% C1 / 35% C2 / 20% C3a / 20% C3b; weights from cb/hard/np1500/NP246/sealed20 — no hard-only decisions), class-stratified gate from §0.
- Pick **CV-best** (highest class-gated MRR) and **conservative hedge** (S27 + only the two audited upgrades + H1 admission; no C2a extension, no reranker). Correlate them: if their predicted change-sets overlap >50%, replace the hedge with the 0.531 replica.
- Public LB is used only to catch catastrophes (>0.008 drop), never to select between candidates (124-sample noise floor ≈ ±0.007 per flip).

**Stop/pivot rules (score-climb hard rule 5):** last 48h = selection/hedge/format only; two consecutive no-OOF-gain rounds on any hypothesis ⇒ return to §1 diagnosis; any relational model that cannot beat the Tanimoto-centrality control is never evaluated further.

---

## 6. Honest Gold probability & hard truths

**Forecast table (no hype):**

| Scenario | Final LB | Probability |
|---|---|---:|
| Bet-A reranker OOD-fails (S26/S22 déjà vu) + private Class-2-heavy | 0.531–0.534 | ~25% |
| Floor-only: S27 + H1/H2 cheap wins land partially | 0.534–0.539 | ~45% |
| Bet-A passes gates, private has healthy Class-3a share | 0.540–0.545 | ~20% |
| Upper tail: reranker + admission + favorable mix all land | **0.545–0.549 → Gold** | **~10–15%** |
| #1 territory (0.575) | — | <1% without an external discrete source we don't have |

**P(Gold ≥ 0.545) ≈ 10–15%; P(≥ gold cutoff ~0.542) ≈ 20–30%.** Modal outcome: 0.536–0.540, i.e., a strong top-25 finish, medal-adjacent, but not Gold.

**What makes Gold realistic:** (1) the measured NP246/C3a headroom is real and large (R@25 99→197, +0.01212 F7a); (2) the C2a ICE-blind asymmetry gives a genuine, reproducible +0.004 already in hand; (3) one GPU, ample hours, and the clean slate split exist; (4) 14 slots and 6.3 days are enough for exactly one disciplined 48–72h model bet.

**What kills it:** (1) **S26 and S22 are two prior failed candidate-set models** — the same failure modes (set-centrality shortcut; synthetic-domain OOD) are the two likeliest ways Bet A dies; (2) private enrichment of Class-3b (absent from every DB) makes any retrieval/rerank pipeline structurally incapable of +0.545; (3) the 124-molecule public split is noise — the final 2-slot decision is essentially unmeasurable there; (4) Zero-NIST locks out the library that most plausibly explains the 0.575 leaders; (5) the T4 8.5h ceiling forces zero slack — a mis-budgeted inference stage silently fails closed.

**Non-negotiable guardrails carried forward:** hard-panel truth-centroid artifact ⇒ no hard-only tuning, ever; C2 arm-b ⇒ dead; `lib_max` guard stays ≥0.825; every upgrade must pass the pre-registered class-stratified Gold gate; final submissions pass `submission_guard.py`; Zero-NIST verified against `train.parquet` ingest libraries (no NIST source present).

---

## Appendix — frozen evidence anchors

- Error budget / KEEP1 strata / C3a autopsy: `experiments/cv42_error_budget/item2_error_budget_summary.txt`
- Arm-1B de-walling + mass-window ablation: `experiments/cv42_item3_track1/item3_track1_ablation_summary.txt`
- Certified ruler (sealed20/NP246/V66AG parity): `experiments/cv42_ruler/cv42_ruler_summary.txt` + `cv42_ruler_report.json` (manifest SHA `7e2c71d1…`)
- S26 kill + centroid artifact: `documents/casmi26-codex-item4-pilot-audit-20261207.md`
- S22/F3/F4 genuine kills: `documents/casmi26-codex-4-hard-signals-audit-20261207.md`
- Gold gate text: `scripts/cv42_eval_ruler.py` (≈line 944)
- C2 Cell 41 source: `notebooks/public_audit_1208/sanpier_0531/casmi26-lb-0-531-neural-rank-1-swap.ipynb` (cell 41); S27 stage script: `scripts/stage_s27_0531_floor.py`

*Structural analogies used per kaggle-score-climb: `llm-science-exam` (retrieval ceiling decides podium — supports H1 first), `wikipedia-image-caption` (listwise set-context beats pointwise for top-K — supports H3), metric-arbitrage rule "top-K: rank/calibration-invariant fusion + conditional additions can be free wins — supports H2/H6). All local numbers are CV4.2-ruler or audit-reproduced measurements, not LB-selected claims.*
