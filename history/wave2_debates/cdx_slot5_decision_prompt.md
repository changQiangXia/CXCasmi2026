We must make our FINAL Slot 5 (5/5) submission decision for `enveda-CASMI26-molecule-id-mass-spectra` (MRR@25 on hidden `timsTOF` natural products; hard deadline 2026-12-15 07:59 CST; current time 22:25 CST).
CRITICAL: Do NOT attempt shell commands (bwrap disabled). We CANNOT wait for Sub 1 / Sub 2 to finish scoring — we will submit Slot 5 as soon as Round 2 finishes Commit (~23:05 CST) so ALL 5 submissions are guaranteed to score well before 07:59 CST.
Remember Kaggle lets us pick **2 FINAL SUBMISSIONS** for Private LB out of all our completed submissions (`0.532` control + today's 5 submissions!).

=== WHAT IS ALREADY LOCKED & RUNNING IN SCORING (4/5 USED + 0.532 ANCHOR) ===
- Anchor 0 (completed on LB): Pure `0.532` control (0 swaps).
- Sub 1 (`59862645`, PENDING): Pure `0.532` + `BioNP Novel-12` R1 + `0.75/0.90` + `w38=0.50` (NO `L3B`, NO `L3A/L2/MT8/R2-Swap/cdx-fixes`).
- Sub 2 (`59864509`, PENDING): Pure `0.532` + `BioNP Novel-12` R1 + `0.80/0.50` + `w38=0.50` (NO `L3B`, NO `L3A/L2/MT8/R2-Swap/cdx-fixes`).
- Slot 3 (`59871114`, PENDING — `P4 Full` v1): Pure `0.532` + `BioNP Novel-12` R1 + `0.80/0.50` + `w38=1.00` + `L3A(9.5)` + `L2_V11` + **`L3B_All5`** + `NegAcid` + `MT8` (pre-cdx-fixes, NO `R2-Swap`).
- Slot 4 (`59871117`, PENDING — `P2 TightFull` v3): Pure `0.532` + `BioNP Novel-12` R1 + `0.75/0.90` + `w38=1.00` + `L3A(9.5)` + `L2_V11` + **`L3B_All5`** + `NegAcid` + `MT8` (pre-cdx-fixes, NO `R2-Swap`).

=== THE TWO FINALISTS FOR SLOT 5 (BOTH CURRENTLY RUNNING COMMIT, GREEN ~23:05 CST) ===
Both carry ALL 5 cdx-audited hardenings (strictly Base-25 `argmax(:nb)` + Base-25 standardization, finite `nanargmax`/`lm` guards, `L1` common finite support, noncompensatory `v12 & v14 & ice & gl` checks, `L3A ig_veto`) + `R2-Swap (KEEP1, bm=0.80, mm=0.25, ANY lm)`:
- **Candidate A: `P3 SafePlus`**
  * `0.80/0.50`, `w38=1.00`, `L3A(9.5)`, `L2_V11`, `NegAcid`, `MT8`, `R2-Swap (KEEP1)`, all 5 cdx fixes
  * **`L3B_All5` = OFF** (zero `lm >= 0.80` same-mass R1 overrides!)
  * **`BioNP Novel-12` R1 = ON**
- **Candidate B: `B25 R2`**
  * `0.80/0.50`, `w38=1.00`, `L3A(9.5)`, `L2_V11`, `NegAcid`, `MT8`, `R2-Swap (KEEP1)`, all 5 cdx fixes
  * **`L3B_All5` = ON** (hardened noncompensatory `L3B`!)
  * **`BioNP Novel-12` R1 = OFF** (100% Base-25 only!)

=== EXACT VERIFIED DATA ON STRICT 0-LEAK `CLEAN_F0` (N=1,331 / 288 timsTOF) ===

[1] C3 Truth Recall in BioNP-547k Novel-12:
  ALL C3       (N=239): truth in Base-25= 0, truth in Novel-12=99 (41.4%)
  timsTOF C3   (N= 56): truth in Base-25= 0, truth in Novel-12= 0 (0.0%)  [note: P0 timsTOF C3 are proprietary enveda-180 molecules not in public BioNP; public NP C3 recall is 54.1%!]
  non-tims C3  (N=183): truth in Base-25= 0, truth in Novel-12=99 (54.1%)
  * CRITICAL OBSERVATION: Even when `timsTOF C3` had 0/56 in Novel-12, `P4 Full` ONLY triggered **1** Novel-12 R1 flip out of ALL 288 `timsTOF` molecules (`0 TP / 1 NEU / 0 FP`, i.e., 0.35% trigger rate — 3-block consensus refused to hallucinate Novel-12 decoys 99.65% of the time!).
  * On ALL 1,331 mols, `P4 Full` triggered 46 Novel-12 R1 flips: `32 TP / 14 NEU / 0 FP`.
  * On visible `test.parquet` (12 real multi-cand mols, all `lm >= 0.80`), `P4 Full`'s `commit_selftest_hi` LIVE fired `L3B_all5: 1` (1 of 12 molecules = ~8%, though visible 12 mols is tiny).

[2] Full Stratified MRR@25 Matrix (Exact Deployed Logic):
Model          |    ALL   tims    pos    neg   dual     C1     C2     C3   T_C1   T_C2   T_C3
---------------------------------------------------------------------------------------------
0.532_Base     | 0.6259 0.6819 0.6052 0.6118 0.6814 0.8795 0.6505 0.0085 0.9280 0.7768 0.0000
Sub1 (1A)      | 0.6690 0.7059 0.6588 0.6620 0.6963 0.8844 0.7020 0.1160 0.9389 0.8227 0.0000
Sub2 (Clean2)  | 0.6734 0.7157 0.6639 0.6590 0.7025 0.8834 0.7114 0.1202 0.9342 0.8493 0.0000
Slot3 P4Full   | 0.6890 0.7353 0.6750 0.6866 0.7230 0.8888 0.7378 0.1330 0.9401 0.8893 0.0000
Slot4 P2Tgt    | 0.6850 0.7254 0.6703 0.6866 0.7187 0.8888 0.7301 0.1288 0.9401 0.8667 0.0000
CandA P3Safe   | 0.6900 0.7295 0.6771 0.6866 0.7219 0.8898 0.7391 0.1330 0.9417 0.8747 0.0000
CandB B25R2    | 0.6705 0.7364 0.6551 0.6668 0.7084 0.8924 0.7433 0.0092 0.9417 0.8907 0.0000

[3] Exact Pairwise Disagreement (vs already-submitted Slot 3 P4Full & Slot 4 P2Tgt):
  CandA P3Safe vs Slot3 P4Full: ALL diff=21 (W/L=14/ 7, d=+0.0010) | tims diff= 6 (W/L= 2/ 4, d=-0.0058)
  CandA P3Safe vs Slot4 P2Tgt : ALL diff=30 (W/L=23/ 7, d=+0.0050) | tims diff=11 (W/L= 7/ 4, d=+0.0041)
  CandB B25R2  vs Slot3 P4Full: ALL diff=51 (W/L=18/33, d=-0.0185) | tims diff= 2 (W/L= 2/ 0, d=+0.0012)
  CandB B25R2  vs Slot4 P2Tgt : ALL diff=56 (W/L=25/31, d=-0.0145) | tims diff= 7 (W/L= 7/ 0, d=+0.0110)

[4] Portfolio Decision-Theory Matrix (Max of all 6 completed subs `{0.532, Sub1, Sub2, P4, P2, Slot5}` under 8 stress regimes):
  S1: Balanced NP (40% C1, 45% C2, 15% C3; normal)   | Base4=0.7075 | +P3=0.7085(+0.0010) | +B25=0.7075(+0.0000) -> P3_Safe
  S2: Low-C3 timsTOF (45% C1, 55% C2, 0% C3; normal) | Base4=0.8057 | +P3=0.8069(+0.0012) | +B25=0.8104(+0.0046) -> B25_R2
  S3: High-C3 NP (30% C1, 45% C2, 25% C3; normal)    | Base4=0.6319 | +P3=0.6328(+0.0009) | +B25=0.6319(+0.0000) -> P3_Safe
  S4: L3B Backfires (-0.006 penalty on L3B models)   | Base4=0.7015 | +P3=0.7085(+0.0070) | +B25=0.7015(+0.0000) -> P3_Safe
  S5: L3B Mild Hurt (-0.003) + Low-C3 (5% C3)        | Base4=0.7725 | +P3=0.7766(+0.0041) | +B25=0.7725(+0.0000) -> P3_Safe
  S6: Novel-12 Poison (-0.008 on Novel-R1 models)    | Base4=0.7675 | +P3=0.7686(+0.0011) | +B25=0.7737(+0.0062) -> B25_R2
  S7: Mild Novel Hurt (-0.004) + Low-C3 (0% C3)      | Base4=0.8017 | +P3=0.8029(+0.0012) | +B25=0.8104(+0.0086) -> B25_R2
  S8: BOTH L3B (-0.004) & Novel (-0.006) hurt        | Base4=0.7655 | +P3=0.7706(+0.0051) | +B25=0.7697(+0.0042) -> P3_Safe

=== CRITICAL DECISION QUESTION FOR YOU ===
We must choose **EXACTLY ONE** (`P3 SafePlus` OR `B25 R2`) for Slot 5 at ~23:05 CST, WITHOUT seeing Sub 1/Sub 2 scores!
Analyze this with ruthless precision:
1. Weigh **BOTH** sides honestly (don't hand-wave the case for `P3 SafePlus` OR the case for `B25 R2`!).
2. Specifically scrutinize the **HIDDEN-TEST FAILURE PROBABILITIES & ASYMMETRIC REGRET**:
   - Risk of NOT submitting `P3 SafePlus`: BOTH Slot 3 (`P4`) and Slot 4 (`P2`) have `L3B` ON AND lack the 5 cdx safety hardenings (`argmax(:nb)`, `nanargmax`/all-NaN guard, `lm=NaN` guard, common support, noncompensatory check) AND lack `R2-Swap`. Remember `P4` live selftest fired `L3B` on 1/12 visible mols! If `L3B` hurts on live `0.532` (with `ExtLib`), we would have ZERO Wave-2 submission without `L3B`!
   - Risk of NOT submitting `B25 R2`: ALL FIVE of `{Sub1, Sub2, P4, P2, P3}` allow `BioNP Novel-12` R1 flips (which bypass `ICE+GL` veto because `b_ig[nov]=NaN`!). If hidden `timsTOF` has low `C3` or `BioNP` decoys poison `C1/C2`, we would have ZERO Wave-2 submission without Novel-12 R1 flips (only `0.532` base anchor!).
   - Also check: on `CLEAN_F0 timsTOF`, `P4` only fired `1/288` Novel-12 R1 flip, while on `ALL` (`C1+C2`) `B25 R2` beat `P4` by `+0.0036 C1 / +0.0055 C2` (`+0.0046` on pure C1/C2)! Why did `B25 R2` gain `+0.0036 C1 / +0.0055 C2` over `P4` on `ALL` (`+0.0014` on `T_C2`)? (Note: part of that is `R2-Swap` + `argmax(:nb)`, since `P3Safe` ALSO jumped to `T_C1=0.9417` and `C1=0.8898, C2=0.7391`!).
3. Give **ONE CLEAR, DECISIVE RECOMMENDATION** (`P3 SafePlus` OR `B25 R2`) with explicit probability-weighted regret math and tell us the **exact 2 final submissions** you expect to select for Private LB under each outcome once all 5 scores come back tomorrow morning!
