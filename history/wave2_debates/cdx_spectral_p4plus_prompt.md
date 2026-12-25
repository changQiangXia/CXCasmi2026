You are acting as a ruthless Kaggle Grandmaster & Mass Spectrometry Scientist reviewing our latest strict 0-leak experiments for `enveda-CASMI26-molecule-id-mass-spectra` (MRR@25 on hidden `timsTOF` natural products; hard deadline 2026-12-15 07:59 CST; current time 21:31 CST, ~10.5h left).

CRITICAL: Do NOT attempt to run shell commands (bwrap sandbox is disabled in this container). Every single piece of raw forensic data is included verbatim below. Be brutally honest, skeptical, and anti-overfitting. Attack every claim and look for hidden failure modes, parity bugs, or distribution-shift traps!

=== CURRENT LIVE STATE ===
- Pure `0.532` base: 42/42 cells untouched (`pure_r1_only`, BioNP-547k `S38+S39` top-12 retrieval; `2xV12 + 1xV14(s42) + 2xS56-v2`).
- Currently SCORING on Kaggle (2/5 today's quota used; 3/5 strictly untouched):
  * Sub 1 (`1A`): `tau=0.75, bm=0.90, mm=0.15, cap=10%`, `w38=0.50` (`CLEAN_F0`: `76/1`, `ALL=0.6690, tims=0.7059`).
  * Sub 2 (`Clean2`): `tau=0.80, bm=0.50, mm=0.15, cap=14%`, `w38=0.50` (`CLEAN_F0`: `87/2`, `ALL=0.6734, tims=0.7157`).
- Currently PRE-COMMITTING on Kaggle (FREE, 0 Scoring slots used, ETA ~21:55 CST):
  * `P4 Full`: `0.80/0.50 + w38=1.00 + L3A(ppm>9.5) + L2_V11 + L3B_All5(mf>=1.2,ms>=1.2,mb3>=0.5,mj>=0.8,ig_d<0) + NegAcid + MT8`, `cap=16%` (`CLEAN_F0`: `115/0`, `tims 27/0`, `ALL=0.6890, tims=0.7353`, 5/5 Murcko folds).
  * `P2 TightFull`: same with `0.75/0.90`, `cap=14%` (`CLEAN_F0`: `106/0`, `tims 22/0`, `ALL=0.6850, tims=0.7254`, 5/5 Murcko folds).
- Already built on disk for Round 2 Pre-Commit (~21:55 CST):
  * `P3 SafePlus`: `P4` WITHOUT `L3B` (`108/0`, `tims 23/0`, `ALL=0.6860, tims=0.7283`, 5/5 folds).
  * `B25 Full`: `P4` WITHOUT Novel-12 R1 flips (`tims=0.7353`, `C1/C2` highest, `C3=0`).

=== EXPERIMENT: 6 SPECTRAL LIBRARY MATCHING METHODS ACROSS ALL 2.54M SPECTRA IN `train.parquet` (STRICT 0-LEAK `CLEAN_F0` N=1,331 / 288 timsTOF) ===
Zero-leak masking: for `class2/class3`, ALL spectra of query `ik14` excluded; for `class1`, query's entire `query_lib` excluded.
We also stripped MassBank<->GNPS exact mirror duplicates (`M1_Std_Cosine < 0.999`) to inspect realistic cross-instrument/cross-CE behavior:

[Table A: Realistic Non-Mirror Subset (`M1_Std_Cosine < 0.999`)]
- ALL non-mirror (N=956, C1=199):
  M1_Std_Cosine         | AP=0.2380 totTP=120 | TP@P70= 0 | TP@P80= 0 | TP@P90= 0
  M2_Spectral_Entropy   | AP=0.3309 totTP=123 | TP@P70=38 | TP@P80=22 | TP@P90=22(FP=2)
  M3_PrecMask_MassWt    | AP=0.2673 totTP=119 | TP@P70= 0 | TP@P80= 0 | TP@P90= 0
  M4_Reverse_Cosine     | AP=0.3273 totTP=111 | TP@P70=39 | TP@P80=38 | TP@P90=34(FP=3)
  M5a_Comp_Cosine       | AP=0.2722 totTP=117 | TP@P70=11 | TP@P80=10 | TP@P90=10(FP=1)
  M5b_Comp_Entropy      | AP=0.3199 totTP=119 | TP@P70=26 | TP@P80=25 | TP@P90=23(FP=2)
  M6_CrossAdduct_ModCos | AP=0.0863 totTP= 49 | TP@P70= 0 | TP@P80= 0 | TP@P90= 0
- timsTOF non-mirror (N=238, C1=60):
  M1_Std_Cosine         | AP=0.3582 totTP= 53 | TP@P70= 0 | TP@P80= 0 | TP@P90= 0
  M2_Spectral_Entropy   | AP=0.3956 totTP= 53 | TP@P70= 0 | TP@P80= 0 | TP@P90= 0
  M3_PrecMask_MassWt    | AP=0.3729 totTP= 52 | TP@P70= 0 | TP@P80= 0 | TP@P90= 0
  M4_Reverse_Cosine     | AP=0.4012 totTP= 48 | TP@P70=14(FP=6) | TP@P80= 0
  M5b_Comp_Entropy      | AP=0.3396 totTP= 50 | TP@P70= 0 | TP@P80= 0
  M6_CrossAdduct_ModCos | AP=0.3913 totTP= 37 | TP@P70=21(FP=9) | TP@P80=13(FP=3)

=== THE 3 SPECIFIC POINTS TO SCRUTINIZE JOINTLY ===

--- POINT 1: `M5b_Comp_Entropy` (Multi-CE Composite Spectral Entropy) unlocking `lm >= 0.80` on top of `P4 Full` ---
- Before subtracting `P4 Full`: `M5b_ik != base_R1_ik` unlocked `16 TP / 0 FP (tims 5/0)`.
- AFTER subtracting molecules already fixed by `P4 Full` (`L3A + L3B`):
  * `P4 Full` had ALREADY independently caught 4 of the 5 `timsTOF` false-cosine hits!
  * Residual `P4 + M5b_disagree_unlock`: `+sw=7 (+TP/FP=4/0, tims 1/0) | dP4_ALL=+0.0017 (P=0.979) dP4_Tims=+0.0017 (P=0.624) f=3/5`.
  * Cost: scanning 2.9 GB `train.parquet` (2.54M spectra) inside Kaggle Cell 42 (~3–6 min CPU + new code path).
- Our tentative verdict on Point 1: DROP `M5b` runtime library scan; treat its 4/5 overlap with `P4 Full` as independent confirmation that `P4`'s `L3A + L3B` is catching real false-cosine hits.

--- POINT 2: `M6_CrossAdduct_ModCos` (Cross-Adduct Neutral-Mass Modified Cosine) on `lm < 0.80` ---
- On `timsTOF non-mirror`, `M6` was the ONLY metric hitting `TP@P80 = 13 (FP=3)` (vs `0` for `M1..M5`).
- Incremental hits on `lm < 0.80` NOT already fixed by `P4 Full` (`M6 >= 0.65` & `ik_hit` in slate & `Fwd > R1` & `S56 > R1`):
  6 rows total:
  ('APODVSVTRILENH', j= 7, lab_j=0, lab_0=0, tims=0, sc=0.655) [NEU]
  ('HPMBMJNAPIPXFK', j= 1, lab_j=0, lab_0=0, tims=0, sc=0.739) [NEU]
  ('NRNSOEIINXSQRA', j=13, lab_j=1, lab_0=0, tims=0, sc=0.827) [TP]
  ('CTRLABGOLIVAIY', j= 4, lab_j=1, lab_0=0, tims=1, sc=0.834) [TP, timsTOF]
  ('LDUWZDLQTJPRSA', j=25, lab_j=1, lab_0=0, tims=0, sc=0.840) [TP]
  ('PRAUVHZJPXOEIF', j= 4, lab_j=1, lab_0=0, tims=1, sc=0.849) [TP, timsTOF]
  -> Above `sc >= 0.80`: 4/4 = 100% TP / 0 FP (2 timsTOF jumping Rank 4 -> Rank 1).
- Note: Also on `test.parquet` (visible 400 mols), adducts are `[M+H]+` (959), `[M-H]-` (193), `[M+CH2O2-H]-` (31), `[M+Na]+` (22), `[M+NH4]+` (4), `[M+K]+` (2), `[M+Cl]-` (2).
- Cost: scanning 2.9 GB `train.parquet` on Kaggle + tiny sample size (`n=4` incremental above 0.80).
- Question for cdx: Is `M6` truly too small/risky (`n=4`, new 2.9 GB scan) to ship tonight, OR is there an ultra-clean low-risk way we're overlooking?

--- POINT 3: `P4+` — Relaxing `lm >= 0.80` `L3B` to `L1_ig0_Base25_on_hi` (ZERO library scan!) ---
When we ran a no-library-scan control group on `lm >= 0.80` (Base-25 only, `t1c >= 2, bm >= 0.50, mm > 0.15, strict b_ig[0] - b_ig[top] < 0.0`), it added `+9 TP / 0 FP (tims +3/0)` over `P4 Full` (`dP4_ALL=+0.0038 P=1.000, dP4_Tims=+0.0052 P=0.948, 5/5 Murcko folds -> ALL=0.6928, tims=0.7405, 124/0, tims 30/0`).

Forensic dump of ALL 12 incremental flips of `P4+` over `P4 Full`:
  NEU | BHZCGCMWEVHUBA class3 pos_only T=0 lm=1.000 j= 8 t1c=2 | mf=1.02 ms=0.76 mb3=0.28 mj=+0.35 igd=-0.89 | M1=1.000 M2=1.000 M5b=0.903 M5b_eqR1=False
  TP  | FYJSGDZVYSZEGA class2 pos_only T=0 lm=0.818 j= 3 t1c=3 | mf=0.54 ms=1.42 mb3=1.24 mj=+0.54 igd=-1.01 | M1=0.875 M2=0.847 M5b=0.607 M5b_eqR1=False
  TP  | GHVQAOGYNZNTIA class2 dual     T=0 lm=0.847 j= 1 t1c=3 | mf=2.97 ms=1.60 mb3=0.27 mj=+2.31 igd=-2.40 | M1=0.853 M2=0.706 M5b=0.651 M5b_eqR1=True
  TP  | LBTVPCNUFWRAPL class2 pos_only T=0 lm=0.833 j= 1 t1c=3 | mf=0.39 ms=1.37 mb3=1.77 mj=+0.57 igd=-0.81 | M1=0.857 M2=0.844 M5b=0.631 M5b_eqR1=False
  TP  | MJLXQSQYKZWZCB class1 pos_only T=0 lm=0.841 j= 1 t1c=3 | mf=0.89 ms=0.70 mb3=0.38 mj=+0.62 igd=-2.42 | M1=0.910 M2=0.822 M5b=0.787 M5b_eqR1=False
  TP  | MOJCRKUJMQLFQT class2 dual     T=1 lm=0.927 j= 1 t1c=3 | mf=1.18 ms=2.14 mb3=0.96 mj=+1.16 igd=-0.44 | M1=0.903 M2=0.841 M5b=0.822 M5b_eqR1=True
  TP  | NGJXQMKEYFGSIJ class2 dual     T=1 lm=0.816 j= 1 t1c=3 | mf=1.43 ms=3.33 mb3=0.39 mj=+1.87 igd=-1.34 | M1=0.936 M2=0.898 M5b=0.747 M5b_eqR1=True
  TP  | PCYQRXYBKKZUSR class1 pos_only T=0 lm=0.986 j= 2 t1c=2 | mf=3.92 ms=2.79 mb3=0.25 mj=+3.67 igd=-3.33 | M1=0.935 M2=0.874 M5b=0.841 M5b_eqR1=True
  NEU | QXIRGHDDMKXPSQ class3 pos_only T=1 lm=0.856 j= 1 t1c=3 | mf=2.21 ms=0.54 mb3=2.42 mj=-0.33 igd=-1.60 | M1=0.874 M2=0.827 M5b=0.536 M5b_eqR1=False
  TP  | VMDUABMKBUKKPG class2 pos_only T=0 lm=0.844 j= 2 t1c=3 | mf=5.51 ms=4.05 mb3=3.23 mj=+3.87 igd=-3.49 | M1=0.861 M2=0.803 M5b=0.723 M5b_eqR1=True
  NEU | WKJOGUYMFQCYAR class2 dual     T=1 lm=0.880 j= 1 t1c=2 | mf=2.70 ms=2.94 mb3=2.64 mj=+2.23 igd=-2.66 | M1=0.903 M2=0.839 M5b=0.789 M5b_eqR1=False
  TP  | YDNJIQXKTBQDMF class2 pos_only T=1 lm=0.976 j= 1 t1c=2 | mf=3.63 ms=3.94 mb3=1.18 mj=+2.52 igd=-1.28 | M1=0.984 M2=0.963 M5b=0.882 M5b_eqR1=False

CRITICAL SUB-DISCOVERY ON POINT 3:
- Notice `VMDUABMKBUKKPG` (`mf=5.51, ms=4.05, mb3=3.23, mj=+3.87, igd=-3.49`) and `YDNJIQXKTBQDMF` (`T=1, mf=3.63, ms=3.94, mb3=1.18, mj=+2.52, igd=-1.28`) were MISSED by `P4 Full`'s `L3B` ONLY because `L3B` took `nanargmax(b_fwd)` / `nanargmax(b_xat)` over all 37 candidates (including Novel-12) instead of restricting `argmax` to `Base-25` (`:nb`)!
- Also notice `15-point sensitivity + RAM pre-filter sweep` of `P4+`:
  * `Base P4+ (jn=any)`          : RAMpref=265/633 (41.9%) | +sw=12 TP/FP= 9/0(T:3/0) | dALL=+0.0038(P=1.000) dTims=+0.0052(P=0.948) f=5/5
  * `P4+ bm=0.80`                : RAMpref=265/633 (41.9%) | +sw=10 TP/FP= 8/0(T:3/0) | dALL=+0.0034(P=1.000) dTims=+0.0052(P=0.948) f=4/5
  * `P4+ mm=0.25`                : RAMpref=265/633 (41.9%) | +sw=11 TP/FP= 8/0(T:3/0) | dALL=+0.0033(P=0.999) dTims=+0.0052(P=0.948) f=5/5
  * `P4+ ig_d < -0.25`           : RAMpref=165/633 (26.1%) | +sw=12 TP/FP= 9/0(T:3/0) | dALL=+0.0038(P=1.000) dTims=+0.0052(P=0.948) f=5/5
  * `P4+ ig_d < -0.50`           : RAMpref=120/633 (19.0%) | +sw=11 TP/FP= 8/0(T:2/0) | dALL=+0.0034(P=0.999) dTims=+0.0035(P=0.865) f=5/5
  * `P4+ ig_d < +0.30 (relaxed!)`: RAMpref=351/633 (55.5%) | +sw=13 TP/FP= 9/0(T:3/0) | dALL=+0.0038(P=1.000) dTims=+0.0052(P=0.948) f=5/5
  * `P4+ jn4 >= 0.30 & ig_d<-0.25`: RAMpref=78/633 (12.3%) | +sw=11 TP/FP= 9/0(T:3/0) | dALL=+0.0038(P=1.000) dTims=+0.0052(P=0.948) f=5/5
  * `P4+ jn4 >= 0.50`            : RAMpref= 72/633 (11.4%) | +sw=10 TP/FP= 9/0(T:3/0) | dALL=+0.0038(P=1.000) dTims=+0.0052(P=0.948) f=5/5

=== QUESTIONS FOR YOU (ANSWER CONCISELY, SHARPLY, ZERO FLUFF) ===
1. **Audit Point 1 (`M5b` Multi-CE Entropy)**, **Point 2 (`M6` Cross-Adduct ModCos)**, and **Point 3 (`P4+` `L1_ig0_Base25_on_hi` + `jn4 >= 0.50` + fixing `argmax(:nb)`)**:
   - Where are the hidden overfitting / distribution-shift / leakage / runtime traps in EACH of Points 1, 2, 3?
   - Specifically for Point 3: Is `P4+ (jn4 >= 0.50, ig_d < -0.25, Base-25 argmax)` genuinely clean and non-overfit, OR is there a dangerous hidden-test failure mode when overriding `lm >= 0.80` (especially notice `lm = 0.927, 0.976, 0.986` TPs and `lm = 1.000` NEU!)? Why did `M1` & `M2` score `0.935–0.984` on `PCYQRXYBKKZUSR` (`class1`) and `YDNJIQXKTBQDMF` (`class2`) yet Base-R1 was STILL wrong?
   - Notice also: on `CLEAN_F0`, `p0_top25_slates` is `0.524` base (not live `0.532` with `ExtLib` / `Cell 40`). Could `ExtLib` in live `0.532` behave differently from `p0_lib_matches` on `lm >= 0.80`?!
2. **Concrete Round 2 Pre-Commit Recommendation (at ~21:55 CST when `P4` & `P2` finish)**:
   - We have 2 free Pre-Commit slots in Round 2 (0 Scoring quota used). Should Round 2 be:
     (A) `P3 SafePlus` (no `L3B` firewall) + `P4+ (jn4>=0.50, ig_d<-0.25, Base-25 argmax)`?
     (B) `P3 SafePlus` + `B25 Full` (no Novel-12 R1)?
     (C) Something else?
   Give a decisive, rank-ordered verdict with hard reasoning.
