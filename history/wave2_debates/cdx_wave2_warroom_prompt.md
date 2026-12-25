# CASMI26 Endgame War Room: Wave 2 Strategy Co-Design (~12.5h to deadline, 3/5 scoring slots left, RTX 4080 IDLE)

## 1. Live Status & Hard Ground Truth
- **Deadline**: 2026-12-15 07:59 CST (~12.5h remaining). Top LB: #1=0.595, #10=0.565, #20=0.557; our verified pure control = 0.532.
- **Wave 1 (2/5 scoring slots)**:
  - **Sub 1 (`1A`)**: Exact Pure `0.532` (42/42 byte-identical) + Purified `529 Self3P` R1 (`tau_lib=0.75, bm=0.90, mm=0.15, ig0<1.20, cap=10%`, `2×V12 + 1×V14(s42) + 2×S56-v2 + S38/S39 + BioNP-547k`, R2-25 untouched). **Commit COMPLETE (0 err, 11.1m Cell 43, total 56m), SUBMITTED to Scoring (`ref 59862645`, PENDING)!**
  - **Sub 2 (`Clean2`)**: Exact Pure `0.532` + Relaxed `Self3P` R1 (`tau_lib=0.80, bm=0.50, mm=0.15, ig0<1.20, cap=14%`, R2-25 untouched). **Commit RUNNING** (ETA ~19:27 CST, will submit as 2/5).
  - **Wave 2 Quota**: **3/5 scoring slots strictly reserved** for Wave 2 tonight!
  - **Live Kaggle T4 timing budget**: `0.532` base + Cell 43 (`V12 2s + V14 1s + S56 2s + S38/39 + BioNP`) leaves **~4 hours spare GPU time** on hidden rerun. Also noticed in Sub 1 live visible `test.parquet` audit: `med_off = {pos_only: -2.31 ppm, dual: -1.69 ppm}` — confirming Bruker timsTOF systematic `-1.5..-2.0 ppm` calibration offset on real test!
- **Calibrated Transfer Reality (from last night's 5 live LB scores)**:
  - Live `T0` (-0.028) & `T0B` (-0.009) vs local `CLEAN_F0` (+0.027 / +0.036): **local R2–25 gains on `lm < 0.80` had WRONG SIGN** because live `0.532` ALREADY runs `Cell 41 8×NEON17 + JN4` + `FR3to25` on `lm < 0.80`, whereas local `CLEAN_F0` `base_rank` lacks NEON17!
  - By contrast, **Rank-1 swaps transfer with the RIGHT sign** (`T0B -> T2B`: live `+0.006`, local `+0.012..+0.026` -> ~`0.25–0.50x` real transfer!), because `0.532` locks Rank-1 (`KEEP1`)!

## 2. Empirical Excavations Completed (Strict 0-Leak, Zero-NIST!)

### A. What We KILLED (Honest Negative Results — Do NOT Waste Time)
1. **`zjzdgrzh` CC0-1.0 `V14-56ch` & `V18-RRKM56` checkpoints**: Benchmarked strictly doubly-0-leak on `ENP-48` (`CLEAN_F0 ∩ NP246`): `zjz_v14_56 = 0.4952`, `zjz_v18_rrkm = 0.4836`, BOTH `-0.10..0.11` behind our `V14_2seed (0.5947)` with `rho = 0.88–0.90`; blending with our models **HURT** (`0.6037 -> 0.5893, -0.0144`). **KILLED.**
2. **`SMARTS 1-step biotransformation` on `C4` (`smarts_biotransform.py`)**: `0/181` rescued on `CLEAN_F0` (`0/57` timsTOF). **KILLED.**
3. **Expanding `BioNP-547k` cutoff from `k=12` to `k=50`**: Only `7/1331` (`1/288` timsTOF) C4 molecules exist in BioNP-547k within `±5 ppm`. **KILLED.**
4. **`S55` / `S55-v2`**: `ALL=0.4109, tims=0.4997`. **KILLED.**

### B. SIX VERIFIED HIGH-SIGNAL BREAKTHROUGHS (All Zero-Leak!)

#### Breakthrough 1 — `DreamsFP-D2` (`ahmedberatozer/casmi26-dreamsfp-d2`, MIT/CC-BY-4.0, NOT in `0.532`, ~5s GPU total, 0 upload time!)
- Full 7-layer DreaMS Transformer fine-tuned (`n_peaks=100`, 60k steps) to predict exact **10,226-bit** CASMI26 chemical fingerprint logits (`f @ z_mol`).
- **Strictly doubly-0-leak test (`CLEAN_F0 ∩ D2-holdout`, `N=107`, `timsTOF=62`: 60 `np` + 36 `nplib` + 5 `twin` + 4 `plusk` + 2 `syn`)**:
  - Solo `timsTOF MRR@25`: **`dreamsfp_d2 = 0.6437`** (#1 non-ICEBERG model!! vs `V14_2seed = 0.6134`, `V12 = 0.5547`, `S56-v2 = 0.5297`, `S38 = 0.5592`, `S39 = 0.5593`, `V10 = 0.5345`, `V11 = 0.4787`)!
  - Orthogonality (`median Spearman rho` vs `dreamsfp_d2`): **`V14_2seed = 0.433`**, `V12 = 0.447`, `S56-v2 = 0.474`, `ICE = 0.483`, `GL = 0.434`, `V11 = 0.393`!
  - **Ensemble Jump (37-slate pure ranking on doubly-0-leak `N=107 / tims=62`)**:
    - `OUR 3P (Fwd2 + S56 + S38/S39)`: `ALL = 0.6646 (T1=0.533)`, **`tims = 0.6584 (T1=0.500)`**
    - **`UPGRADED 3P (Fwd2 + S56 + DreamsFP-D2)`**: **`ALL = 0.7377 (+0.0731!! T1=0.617)`**, **`tims = 0.7613 (+0.1029!! T1=0.629)`**!!
  - Note: Public Kaggle also has `saiprakashnayak/casmi26-dreamsfp-d3-full` (CC BY 4.0, Dec 12: `d2` continued 16k steps on full train -> `NP_T 0.677->0.824`, `NP_NEG 0.597->0.766`), AND we have `train_dreams_fp.py` on disk + idle RTX 4080!

#### Breakthrough 2 — Fixing the Buggy Absolute `ig0 >= 1.20` Veto -> Relative `ig_drop = ig_z[0] - ig_z[j] < 0.60` (on Base-25; fallback `ig0 < 1.20` on Novel-12 where `ig[nov]=NaN` live!)
- Root cause: On hard isomer slates, BOTH wrong R1 (`0`) and true isomer (`j`) score high under ICEBERG/GLACIER (`ig_z ~ +1.5..+2.5`), and ICE/GL often scores `j` HIGHER than `0` (`ig_drop < 0`)! Our `ig0 >= 1.20` veto blindly blocked **22/28 (`15 TP / 0 FP` ALL; `8 TP / 0 FP` timsTOF!!)** where `ig_drop < 0`!
- **Exact LIVE-Kaggle-Availability Simulation on STRICT `CLEAN_F0 (1,331)` & `timsTOF (288)` (masking `ig[nov]=NaN`, `jn4[nov]=NaN`)**:
  - `Sub 2 Clean2 (baseline)`: `n=173, TP/FP = 89/3 (T: 15/2), ALL = 0.6737, tims = 0.7081`
  - **`+L1 (ig_drop<0.60 b25, ig0<1.2 nov, +V14_2seed, cap16%)`**: `n=185, TP/FP = 96/3 (T: 21/2, +6 TP / 0 FP on tims!!), ALL = 0.6764 (+0.0027), tims = 0.7202 (+0.0122, P=0.999)`!

#### Breakthrough 3 — RAM-Only `V11/JN4` Tier-B Parliament (Zero Extra GPU Models!) + `V14-D3` 2-Seed RRF (`s42 + s137` already verified on disk!)
- In `CLEAN_F0`, `V11_cv` (`tims=0.645, rho_v14=0.459`) & `V7CP_cv` (`tims=0.641, rho_v14=0.501`) are ALREADY in `_C2_E160_STATE` RAM at `0.0s` cost!
- Adding Tier-B (`lm < 0.80`, Base-25, `Fwd2 == S56 != 0`, `m_fwd >= 0.80, m_s56 >= 0.60, m_v11 >= 0.25, ig_safe`):
  - **`LIVE +L1+L2 RAM-only (cap18%)`**: `n=209, TP/FP = 112/4 (T: 22/2), ALL = 0.6839 (+0.0102 vs Sub 2, P=1.000), tims = 0.7220 (+0.0139 vs Sub 2, P=1.000)`!

#### Breakthrough 4 — Goldmine B (`lm >= 0.80` Ultra-Strict 4-Family Unanimous R1 Override + `timsTOF -1.5 ppm` Out-of-Mass-Band R1 Rescue!)
- **Discovery**: On `CLEAN_F0` `timsTOF (288)`, true candidate ppm median = **`-1.50 ppm`** (5–95%: `[-3.42, +0.92]`). Whenever Base R1 is outside `|ppm0 + 1.5| > 7.0 ppm` AND at least 1 in-band candidate exists, **Base R1 is WRONG `14/14 = 100.0%` of the time** (often adduct/library confusion: `-65,786 ppm`, `-20.4 ppm`, `-18.9 ppm` even when `lm = 0.85–1.00`!).
- Even on `same_fm = True` with `lm ∈ [0.83, 0.99]`, when ALL 4 independent paradigms (`Fwd2 >= 1.2, S56 >= 1.2, JN4 >= 0.8, Bi >= 0.2`) unanimously pick the SAME challenger (`j != 0`) with `ig_safe`, it is **16 TP / 0 FP on ALL (`5 TP / 0 FP` on timsTOF)**!
- **`LIVE +L1+L2+L3 RAM-only (cap20%)`**:
  - `n=223, TP/FP = 124/4 (T: 28/2!! — NEARLY DOUBLE Sub 2's timsTOF TPs with 0 EXTRA FPs!!)`
  - **`ALL = 0.6886 (+0.0150 vs Sub 2, 5/5 Murcko folds, P=1.000)`**, **`tims = 0.7330 (+0.0249 vs Sub 2, P=1.000)`**!
  - Even under tight `cap=14%`: `n=186, TP/FP = 108/3 (T: 21/2)`, `ALL +0.0080 (P=0.996)`, `tims +0.0104 (P=0.960)`!

#### Breakthrough 5 — Pure Physics Zero-Weight Post-Processing (`MASS-TOP8`, `neg_only` Acidic-Site Gate, `lm >= 0.80` R2–25!)
- **`MASS-TOP8`** (`hewulayu/jacquesbuis` Apache-2.0): stable partition of Ranks 2–8 putting `|ppm - (-1.5)| <= 7.0` ahead of out-of-band wrong-formula candidates (`KEEP1`, 2s CPU, 0 weights): `+0.0013` ALL (`5/5f, P=1.000`), `+0.0010` timsTOF.
- **`neg_only` Acidic-Site Physical Bayes Factor**: True `neg_only` mols have NO acidic proton (`acid=0`) only `2.1%` vs `16.0%` for decoys (**8:1 physical Bayes factor**!).
- **`lm >= 0.80` R2–25 Reranking** (ONLY where `0.532` `NEON17` was shielded off -> **ZERO double-counting with NEON17!**): `+0.0065` ALL, `+0.0008` timsTOF.

#### Breakthrough 6 — Unused Local GPU (RTX 4080, 32 GB VRAM, 12.5h left) + `Cell 41 8×NEON17` Read-Only Export (`0s` GPU cost!)
- Exporting `_NEON17_EXPORT` (`sig_self` & `sc` from Cell 41) adds an 8-architecture neural committee at `0.0s` cost (as an additional R1 verifier/brake on `lm < 0.80`, AND enables true continuous-score `s0 + w * z_new` if we ever test R2–25!).
- **Idle RTX 4080 Question**: With ~12.5h left (and Kaggle commits taking ~1h + scoring ~4-5h, so final Wave 2 commits MUST be pushed by **~01:00–02:00 CST**, i.e., **~6–7 hours from now!**), is it worth spending **2–3 hours** training a brand-new model on RTX 4080, OR is our highest ROI to:
  1. First **evaluate & integrate `DreamsFP-D2` (and check `dreamsfp_d3_full` compliance/legality + `BioNP-547k` retrieval upgrade via `DreamsFP-D2`!)** + **Levers L1–L5** + **`V14-D3` 2-seed (`s42 + s137`)** + **`Cell 41 NEON17` export**?
  2. And if we DO run a **2–3h RTX 4080 training run** starting right now, WHICH ONE has the highest probability of beating `0.545–0.560+` on live hidden `timsTOF`:
     - **Train Option A**: Fine-tune **`DreamsFP-D2`** (`train_dreams_fp.py` is on disk!) on **`CLEAN_F0` zero-leak fold -> verify on `CLEAN_F0 (1,331)` & `timsTOF (288)` -> then `full_train` (`enveda-180 + enveda-np` upweighted + hard same-formula isomers)** (`~2.5h` total!)?
     - **Train Option B**: Train **`S57` (`S56-v3`)**: upgraded DreaMS + Fragment-Cross-Attention with **`timsTOF` upweighting + 56-ch NP neutral-loss/submass + `neg_only` acidic-site conditioning** (`~2h`)?
     - **Train Option C**: Fine-tune **`GLACIER`** on `enveda-180` + `enveda-np` (like `jacquesbuis` T1 did) — wait: GLACIER only covers positive mode!
     - **Train Option D**: Do NOT train a hasty new model; instead spend 2h doing **bulletproof 0-leak validation + exact `0.532` parity + `DreamsFP-D2` BioNP retrieval upgrade + `NEON17` R1 brake + 3 diversified Wave 2 slots**!

## 3. Your Task (Be RUTHLESS, Adversarial, Concrete!)
Please critique EVERY breakthrough above and give us a razor-sharp **Wave 2 Master Plan** for our **3 remaining scoring slots** (plus what to do RIGHT NOW with our idle RTX 4080!):
1. **Trap Audit (Where could ANY of Breakthroughs 1–6 FAIL on hidden live `0.532` LB?)**:
   - Specifically attack: (a) **`L1 (ig_drop < 0.60)`**: could lowering the ICE/GL brake hurt on live `0.532` if `ICE/GL` on hidden test is better calibrated than on `CLEAN_F0`? What is the safest `ig_drop` threshold (`0.0`, `0.3`, `0.5`)?
   - (b) **`L3 (lm >= 0.80` override & `ppm` out-of-band rescue)**: Wait — on `CLEAN_F0`, why did `AFNXNMJOPHUYPO` have `lm = 1.000` and `ppm0 = -65,786 ppm`?! Could that be a `p0` artifact (`lib_max` computed across adducts/masses differently from `0.532`'s `apex_extlib` / `lib_max_map`), OR does `0.532` live ALSO produce `lm >= 0.80` wrong-mass/wrong-isomer R1s? How do we verify safely and guard against hurting `C1` exact matches (`0.88 -> 0.85` would be fatal!)?
   - (c) **`DreamsFP-D2` vs `dreamsfp_d3_full`**: Is `dreamsfp_d2` (MIT/CC-BY-4.0, public since Oct 19, 0-leak verified `+0.103 timsTOF`) 100% safe & compliant? What about `dreamsfp_d3_full` (Dec 12, CC-BY-4.0, no README — risky/unknown provenance vs fine-tuning `d2` ourselves)? And why did `d2` drop `tims` from `0.8778 -> 0.8676` (`TP 2/2 -> 1/2`) in the tiny 10-swap `N=107` R1 test despite jumping pure ranking by `+0.1029`?! (Crucial to diagnose!)
   - (d) **Wait: What about `R2–25` on `lm >= 0.80` (`+0.0065` ALL / `+0.0008` tims) AND `MASS-TOP8` (`+0.0010` tims)?** Could `MASS-TOP8` hurt if hidden `timsTOF` has a slightly different calibration offset (`-2.3 ppm` vs `-1.5 ppm`) or wrong adduct assignment (e.g., `[M-H2O+H]+` / `[M+FA-H]-` missing from `_mt8_add()` dict!)?
   - (e) **WAIT — DID WE MISS ANY MAJOR DIRECTION?!** Think outside the box! (e.g., **replacing `S38+S39` in BioNP-547k retrieval with `DreamsFP-D2`**, **using `DreamsFP-D2` + `OUR` on `0.532` `NEON17` continuous score `s0 + w * z_new`**, **multi-spectrum CE/polarity voting**, **two-stage R1 + safe R2–25**, **final 2-submission portfolio selection**!)
2. **RTX 4080 Verdict**: Given ~6–7 hours before Wave 2 commits must be pushed, pick ONE clear decision (`Train Option A / B / C / D`) with exact ROI math and kill criteria.
3. **Exact 3-Slot Wave 2 Portfolio Architecture (Slots 3, 4, 5 of today's 5/5)**:
   - Remember we will ALREADY see **Sub 1 (`1A`)** and **Sub 2 (`Clean2`)** live LB scores before pushing/scoring Wave 2 (~22:00–23:30 CST)!
   - Design a **decision tree** (conditioned on Sub 1 / Sub 2 live LB!) for **Slots 3, 4, and 5** so each slot tests a genuinely distinct, high-MDE, low-risk breakthrough, maximizing P(medal / >=0.545–0.560+)!

## 4. Two Fresh Forensic Updates (Just Verified!)
1. **Mystery B SOLVED (`lm >= 0.80` false library hits)**: Inspected all 8 `timsTOF` `lm >= 0.80` rescues (`AFNXNMJOPHUYPO`, `BZNMKVBKHXQZFW`, `IDSXPRJCOVQRGF`, `XBGKUDXDITUHPG`, `YONFFALIAYXCNW`, `LTQKWCYHKYDMAY`, `YDNJIQXKTBQDMF`, `HTSIMFPNXXBLBQ`). Every single one is a genuine spectral-library false match (`LIBMATCH r=1 is_truth=False`, cosine 0.83–1.00, either wrong adduct/formula `-22 Da / -20 ppm` OR wrong positional isomer)! Crucially, on ALL 8/8, **EVEN ICEBERG AND GLACIER AGREE `j` CRUSHES `r=1`** (e.g., `ice: 0.08 -> 0.52`, `gl: 0.13 -> 0.47`, `ig_drop < 0.0`!)! So requiring **`ig_drop < 0.0` (ALL 5 paradigms INCLUDING ICEBERG+GLACIER agree!)** on `lm >= 0.80` makes `C1` exact-match collateral damage near-impossible!
2. **Mystery A SOLVED (`DreamsFP-D2` vs `S38+S39`)**: On the `N=107 (tims=62)` doubly-0-leak split, `d2` beat `S38+S39` on 7/8 `timsTOF` misses AND rescued Class-3 novel `AGSLYHYWLYGAOU` (`hit=1` where `S38+S39` missed!), only losing on 1 molecule (`HHJUWIANJFBDHT`, `fwd=+2.29, s56=+3.29, bi=+0.68, d2=-0.56`). Also note: `d2` is NOT in `0.532`, MIT/CC-BY-4.0, takes ~5s GPU total!

Do NOT try to run shell commands (all data you need is above). Reply directly with your ruthless, concrete War Room critique and Wave 2 Master Plan.
